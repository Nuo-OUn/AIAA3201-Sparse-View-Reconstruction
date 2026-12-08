"""Extra-scene ingestion preserves split identity and COLMAP camera geometry."""
import base64
import hashlib
import io
from email.message import Message
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from p4.common import atomic_json, load_json, sha256
from p4.evaluate import prepare_evaluation
from p4.extra_data import adopt_legacy_archive, download_archive, extract_scenes, prepare_colmap_scene, read_reference_model
from p4.geometry import ColmapCamera, ColmapImage, ColmapModel, ColmapPoint, write_colmap_text


class ExtraDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw/room"
        (self.raw / "images").mkdir(parents=True)
        self.k = np.array([[7., 0, 3.8], [0, 6., 2.7], [0, 0, 1.]])
        self.model = ColmapModel(cameras={1: ColmapCamera(1, 8, 6, self.k)},
                                 points3D={1: ColmapPoint(1, np.array([0., 0., 3.]), np.array([50, 60, 70]))})
        for index in range(16):
            name = f"frame_{index:03d}.jpg"
            Image.new("RGB", (8, 6), (index * 10, 30, 50)).save(self.raw / "images" / name)
            pose = np.eye(4)
            pose[:3, 3] = [-index % 4, -(index // 4), 0.]
            self.model.images[index + 1] = ColmapImage(index + 1, 1, name, pose)
        write_colmap_text(self.raw / "sparse/0", self.model)

    def test_split_provenance_and_projection_survive_jpeg_conversion_and_resize(self):
        manifest = prepare_colmap_scene(self.raw, self.root / "prepared", "room", long_edge=4)
        folder = self.root / "prepared/room"
        reference = load_json(folder / "eval_reference.json")
        self.assertEqual(manifest["counts"], {"train": 12, "validation": 2, "test": 2})
        self.assertEqual([f["original_index"] for f in manifest["frames"]], list(range(16)))
        self.assertEqual(manifest["frames"][8]["split"], "test")
        self.assertEqual(manifest["frames"][4]["split"], "validation")
        self.assertEqual(manifest["frames"][0]["source_image_name"], "frame_000.jpg")
        self.assertEqual(reference["reference_kind"], "SfM_reference_nonmetric_not_ground_truth")
        self.assertTrue(reference["reference_reconstruction_may_use_all_RGB"])
        self.assertTrue(all("K_processed" not in f and "c2w" not in f for f in manifest["frames"]))
        # After conversion back to the renderer's COLMAP coordinates, K scales
        # exactly by .5 rather than gaining another half-pixel offset.
        restored = np.asarray(reference["frames"][0]["K_processed"])
        restored[:2, 2] += .5
        np.testing.assert_allclose(restored, np.diag([.5, .5, 1.]) @ self.k)
        self.assertEqual(prepare_colmap_scene(self.raw, self.root / "prepared", "room", long_edge=4), manifest)
        self.assertFalse((folder / "train/sparse").exists())

    def test_prepared_schema_works_with_training_only_independent_evaluator(self):
        manifest = prepare_colmap_scene(self.raw, self.root / "prepared", "room")
        prepared = self.root / "prepared/room"
        dataset = self.root / "initializer/dataset"
        (dataset / "images").mkdir(parents=True)
        training = ColmapModel(cameras=self.model.cameras, points3D=self.model.points3D)
        train_frames = [f for f in manifest["frames"] if f["split"] == "train"]
        for frame in train_frames:
            index = frame["original_index"]
            original = self.model.images[index + 1]
            training.images[index + 1] = ColmapImage(index + 1, 1, frame["image_name"], original.w2c)
            shutil.copyfile(prepared / frame["processed_path"], dataset / "images" / frame["image_name"])
        write_colmap_text(dataset / "sparse/0", training)
        atomic_json(dataset / "manifest.json", {"schema_version": 1, "split": "train",
                    "source_manifest_sha256": sha256(prepared / "manifest.json"),
                    "input_names": [f["image_name"] for f in train_frames],
                    "frames": [{"name": f["image_name"], "sha256": f["processed_sha256"]} for f in train_frames]})
        plan = prepare_evaluation(prepared, dataset, "test")
        self.assertEqual([target["image_name"] for target in plan["targets"]], ["frame_000.png", "frame_008.png"])
        self.assertLess(plan["pose_metrics"]["ate_rmse"], 1e-12)
        np.testing.assert_allclose(plan["targets"][0]["K_colmap"], self.k)
        self.assertEqual(set(plan["alignment"]["fit_image_names"]), {f["image_name"] for f in train_frames})

    def test_unregistered_rgb_is_rejected_without_changing_original_indices(self):
        del self.model.images[1]
        write_colmap_text(self.raw / "sparse/0", self.model)
        with self.assertRaisesRegex(ValueError, "Every original RGB"):
            prepare_colmap_scene(self.raw, self.root / "prepared", "room")
        self.assertFalse((self.root / "prepared/room").exists())

    def test_reuse_refuses_modified_reference_and_rgb(self):
        prepare_colmap_scene(self.raw, self.root / "prepared", "room")
        reference = self.root / "prepared/room/eval_reference.json"
        saved = reference.read_bytes()
        reference.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "reference"):
            prepare_colmap_scene(self.raw, self.root / "prepared", "room")
        reference.write_bytes(saved)
        (self.root / "prepared/room/test/images/frame_000.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pixels changed"):
            prepare_colmap_scene(self.raw, self.root / "prepared", "room")

    def test_binary_api_keeps_official_w2c_and_rejects_unsupported_distortion(self):
        sparse = self.root / "binary"
        sparse.mkdir()
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            (sparse / name).write_bytes(b"synthetic binary placeholder")
        pose = np.eye(4)
        pose[:3, 3] = [1., 2., 3.]
        camera = SimpleNamespace(model=SimpleNamespace(name="OPENCV"), width=8, height=6,
                                 params=[7, 6, 3.8, 2.7, .1, -.2, .03, -.04], calibration_matrix=lambda: self.k)
        image = SimpleNamespace(name="source.jpg", camera_id=4, image_id=9,
                                cam_from_world=lambda: SimpleNamespace(matrix=lambda: pose[:3]))
        reconstruction = SimpleNamespace(cameras={4: camera}, images={9: image})
        with patch.dict("sys.modules", {"pycolmap": SimpleNamespace(Reconstruction=lambda _: reconstruction)}):
            rows, metadata = read_reference_model(sparse)
            self.assertEqual(len(metadata), 3)
            self.assertEqual(rows[0]["distortion"], [.1, -.2, .03, -.04, 0.])
            np.testing.assert_array_equal(rows[0]["w2c"], pose)
            camera.model.name = "OPENCV_FISHEYE"
            with self.assertRaisesRegex(ValueError, "Unsupported distorted"):
                read_reference_model(sparse)

    def test_extract_selects_raw_evidence_and_rejects_traversal_before_publication(self):
        archive = self.root / "data.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for file in self.raw.rglob("*"):
                if file.is_file():
                    z.write(file, "room/" + file.relative_to(self.raw).as_posix())
            z.writestr("room/images_4/frame_000.jpg", b"unselected downsample")
            z.writestr("bicycle/images/frame.jpg", b"unselected scene")
        target = self.root / "selected"
        receipt = extract_scenes(archive, target, ["room"])
        self.assertTrue(archive.is_file())
        self.assertFalse((target / "room/images_4").exists())
        self.assertFalse((target / "bicycle").exists())
        self.assertEqual(extract_scenes(archive, target, ["room"]), receipt)
        with zipfile.ZipFile(archive, "a") as z:
            z.writestr("../outside.txt", b"unsafe")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            extract_scenes(archive, self.root / "unsafe", ["room"])
        self.assertFalse((self.root / "unsafe").exists())
        self.assertFalse((self.root / "outside.txt").exists())

    def test_download_resumes_exact_bytes_and_retains_partial_on_wrong_range(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr("room/images/frame.jpg", b"payload")
        payload = buffer.getvalue()
        target = self.root / "download.zip"
        part = target.with_name(target.name + ".part")
        offset = len(payload) // 2
        part.write_bytes(payload[:offset])
        identity = {"url": "https://example.com/data.zip", "bytes": len(payload), "etag": "source-object", "generation": "123"}
        atomic_json(part.with_name(part.name + ".identity.json"), identity)
        class Response(io.BytesIO):
            status = 206
            headers = {"Content-Type": "application/zip", "Content-Range": f"bytes {offset}-{len(payload)-1}/{len(payload)}",
                       "ETag": '"source-object"', "x-goog-generation": "123"}
        with patch("p4.extra_data.urllib.request.urlopen", return_value=Response(payload[offset:])):
            result = download_archive(target, "https://example.com/data.zip", len(payload), expected_etag="source-object", expected_generation="123")
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(result["sha256"], sha256(target))
        self.assertFalse(part.exists())
        other = self.root / "other.zip"
        other_part = other.with_name(other.name + ".part")
        other_part.write_bytes(payload[:offset])
        atomic_json(other_part.with_name(other_part.name + ".identity.json"), identity)
        response = Response(payload[offset:])
        response.headers = {"Content-Type": "application/zip", "Content-Range": f"bytes 0-{len(payload)-1}/{len(payload)}"}
        with patch("p4.extra_data.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "Content-Range"):
                download_archive(other, "https://example.com/data.zip", len(payload))
        self.assertEqual(other_part.read_bytes(), payload[:offset])

        response = Response(payload[offset:])
        response.headers = {**Response.headers, "ETag": '"different-object"'}
        with patch("p4.extra_data.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "ETag changed"):
                download_archive(other, "https://example.com/data.zip", len(payload))
        self.assertEqual(other_part.read_bytes(), payload[:offset])

    def test_bounded_ranges_resume_then_verify_without_redownloading(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("room/images/frame.jpg", b"retained data" * 1000)
        payload = buffer.getvalue()
        target, state = self.root / "bounded.zip", self.root / "logs/download.json"
        clock, requested, slow = [0.], [], [True]
        class Response(io.BytesIO):
            status = 206
            def __init__(self, start, end):
                super().__init__(payload[start:end + 1])
                self.headers = {"Content-Type": "application/zip", "ETag": '"immutable"',
                                "x-goog-generation": "123", "Content-Range": f"bytes {start}-{end}/{len(payload)}"}
            def read(self, count):
                value = super().read(count)
                if slow[0]:
                    clock[0] = 2.
                return value
        def fetch(request, timeout):
            interval = request.get_header("Range").removeprefix("bytes=")
            start, end = map(int, interval.split("-"))
            self.assertLessEqual(end - start + 1, 1024)
            requested.append((start, end))
            return Response(start, end)
        with patch("p4.extra_data.urllib.request.urlopen", side_effect=fetch), patch("p4.extra_data.time.monotonic", side_effect=lambda: clock[0]), patch("builtins.print"):
            paused = download_archive(target, "https://example.com/archive.zip", len(payload),
                                      expected_etag="immutable", expected_generation="123", max_seconds=1,
                                      range_bytes=1024, progress_path=state)
            self.assertEqual(paused["status"], "paused_at_safe_boundary")
            self.assertEqual(paused["bytes"], 1024)
            self.assertEqual(load_json(state)["bytes"], 1024)
            slow[0] = False
            complete_transfer = download_archive(target, "https://example.com/archive.zip", len(payload),
                                                  expected_etag="immutable", expected_generation="123", max_seconds=10,
                                                  range_bytes=1024, progress_path=state)
        self.assertEqual(complete_transfer["status"], "downloaded_needs_verification")
        self.assertEqual(requested[1][0], 1024)
        self.assertFalse(target.exists())
        self.assertEqual(target.with_name(target.name + ".part").read_bytes(), payload)
        with patch("p4.extra_data.urllib.request.urlopen", side_effect=AssertionError("verify must not download")):
            verified = download_archive(target, "https://example.com/archive.zip", len(payload), verify_only=True)
        self.assertEqual(verified["status"], "complete")
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(verified["source_identity"]["etag"], "immutable")
        self.assertFalse(target.with_name(target.name + ".download.lock").exists())

    def test_active_download_marker_is_not_removed_or_overridden(self):
        target = self.root / "owned.zip"
        marker = target.with_name(target.name + ".download.lock")
        marker.write_text('{"pid":12345}')
        with patch("p4.extra_data.urllib.request.urlopen", side_effect=AssertionError("must not download")):
            with self.assertRaisesRegex(RuntimeError, "Another download owns"):
                download_archive(target, "https://example.com/archive.zip", 100)
        self.assertEqual(marker.read_text(), '{"pid":12345}')

    def test_truncated_response_retries_from_persisted_offset(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("room/images/frame.jpg", b"retained prefix" * 100)
        payload, requested = buffer.getvalue(), []
        target = self.root / "retry.zip"
        class Response(io.BytesIO):
            status = 206
            def __init__(self, start, end, truncated):
                super().__init__(payload[start:start + 73] if truncated else payload[start:end + 1])
                self.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}", "ETag": '"same-object"'}
        def fetch(request, timeout):
            start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            requested.append(start)
            return Response(start, end, len(requested) == 1)
        with patch("p4.extra_data.urllib.request.urlopen", side_effect=fetch):
            result = download_archive(target, "https://example.com/archive.zip", len(payload), expected_etag="same-object")
        self.assertEqual(requested, [0, 73])
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(result["status"], "complete")

    def legacy_fixture(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for file in self.raw.rglob("*"):
                if file.is_file():
                    archive.write(file, "room/" + file.relative_to(self.raw).as_posix())
        payload = buffer.getvalue()
        target = self.root / "legacy.zip"
        part = target.with_name(target.name + ".part")
        offset = len(payload) // 2
        part.write_bytes(payload[:offset])
        url = "https://storage.googleapis.com/example/archive.zip"
        digest = hashlib.md5(payload).hexdigest()
        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": str(len(payload)), "ETag": '"source"', "x-goog-generation": "123",
                       "x-goog-hash": "crc32c=aaaa,md5=" + base64.b64encode(bytes.fromhex(digest)).decode()}
            def geturl(self):
                return url
        return target, part, payload, offset, url, digest, Response

    def test_legacy_adoption_retains_unverified_prefix_then_checks_official_digest(self):
        target, part, payload, offset, url, digest, Response = self.legacy_fixture()
        with patch("p4.extra_data._pid_alive", return_value=False), patch("p4.extra_data.urllib.request.urlopen", return_value=Response()):
            evidence = adopt_legacy_archive(target, url, len(payload), "source", "123", digest, 9864)
        self.assertEqual(part.read_bytes(), payload[:offset])
        self.assertFalse(evidence["prefix_verified"])
        self.assertEqual(evidence["prefix_bytes"], offset)
        self.assertFalse(target.with_name(target.name + ".receipt.json").exists())
        response = Response(payload[offset:])
        response.status = 206
        response.headers = {**Response.headers, "Content-Range": f"bytes {offset}-{len(payload)-1}/{len(payload)}"}
        with patch("p4.extra_data.urllib.request.urlopen", return_value=response):
            # Omission of expected_md5 cannot bypass the retained adoption evidence.
            result = download_archive(target, url, len(payload))
        self.assertEqual(target.read_bytes(), payload)
        self.assertTrue(result["official_md5_verified"])
        self.assertTrue(result["zip_crc_verified"])
        self.assertEqual(result["md5"], digest)
        self.assertEqual(result["sha256"], sha256(target))
        self.assertEqual(result["legacy_adoption"], evidence)
        self.assertEqual(extract_scenes(target, self.root / "selected", ["room"])["archive_sha256"], result["sha256"])

    def test_legacy_corrupt_prefix_retained_and_never_published(self):
        target, part, payload, offset, url, digest, Response = self.legacy_fixture()
        corrupted = bytearray(payload[:offset])
        corrupted[0] ^= 1
        part.write_bytes(corrupted)
        with patch("p4.extra_data._pid_alive", return_value=False), patch("p4.extra_data.urllib.request.urlopen", return_value=Response()):
            adopt_legacy_archive(target, url, len(payload), "source", "123", digest, 9864)
        response = Response(payload[offset:])
        response.status = 206
        response.headers = {**Response.headers, "Content-Range": f"bytes {offset}-{len(payload)-1}/{len(payload)}"}
        with patch("p4.extra_data.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "official MD5 mismatch"):
                download_archive(target, url, len(payload))
        self.assertEqual(part.read_bytes(), bytes(corrupted) + payload[offset:])
        self.assertFalse(target.exists())
        self.assertFalse(target.with_name(target.name + ".receipt.json").exists())
        # Even manually naming the invalid archive cannot bypass extraction guards.
        part.replace(target)
        with self.assertRaisesRegex(ValueError, "official MD5 mismatch"):
            extract_scenes(target, self.root / "bad-extraction", ["room"])
        self.assertFalse((self.root / "bad-extraction").exists())

    def test_legacy_adoption_rejects_metadata_drift_without_identity_publication(self):
        target, part, payload, offset, url, digest, Response = self.legacy_fixture()
        for key, value in (("Content-Length", str(len(payload) + 1)), ("ETag", '"changed"'),
                           ("x-goog-generation", "124"), ("x-goog-hash", "md5=AAAAAAAAAAAAAAAAAAAAAA==")):
            response = Response()
            response.headers = {**Response.headers, key: value}
            with self.subTest(header=key), patch("p4.extra_data._pid_alive", return_value=False), patch("p4.extra_data.urllib.request.urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "HEAD metadata differs"):
                    adopt_legacy_archive(target, url, len(payload), "source", "123", digest, 9864)
            self.assertEqual(part.read_bytes(), payload[:offset])
            self.assertFalse(part.with_name(part.name + ".identity.json").exists())
            self.assertFalse(target.with_name(target.name + ".adoption.json").exists())

    def test_legacy_adoption_refuses_live_process_and_owned_lock(self):
        target, part, payload, offset, url, digest, Response = self.legacy_fixture()
        with patch("p4.extra_data._pid_alive", return_value=True), patch("p4.extra_data.urllib.request.urlopen", side_effect=AssertionError("live download must not be touched")):
            with self.assertRaisesRegex(RuntimeError, "still alive"):
                adopt_legacy_archive(target, url, len(payload), "source", "123", digest, 9864)
        lock = target.with_name(target.name + ".download.lock")
        lock.write_bytes(b"other owner")
        with self.assertRaisesRegex(RuntimeError, "Another download owns"):
            adopt_legacy_archive(target, url, len(payload), "source", "123", digest, 9864)
        self.assertEqual(lock.read_bytes(), b"other owner")
        self.assertEqual(part.read_bytes(), payload[:offset])

    def test_legacy_adoption_accepts_real_repeated_gcs_hash_headers(self):
        target, part, payload, offset, url, digest, Response = self.legacy_fixture()
        response = Response()
        headers = Message()
        for key, value in Response.headers.items():
            if key != "x-goog-hash":
                headers[key] = value
        headers["x-goog-hash"] = "crc32c=HTtu6A=="
        headers["x-goog-hash"] = "md5=" + base64.b64encode(bytes.fromhex(digest)).decode()
        response.headers = headers
        self.assertEqual(headers.get("x-goog-hash"), "crc32c=HTtu6A==")
        with patch("p4.extra_data._pid_alive", return_value=False), patch("p4.extra_data.urllib.request.urlopen", return_value=response):
            evidence = adopt_legacy_archive(target, url, len(payload), "source", "123", digest, 9864)
        self.assertEqual(evidence["official_md5"], digest)
        self.assertFalse(evidence["prefix_verified"])
        self.assertEqual(part.read_bytes(), payload[:offset])


if __name__ == "__main__":
    unittest.main()
