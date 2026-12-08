"""Initializer boundaries: held-out isolation, pixel geometry and audited failure."""
import json
from enum import Enum
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from p4.common import sha256
from p4.geometry import ColmapCamera, ColmapImage, ColmapModel, ColmapPoint, project_points
from p4.initialize import (_vendor, canonical_scene, dense_predictions_to_model, json_safe_options, preprocessing_trace, restore_intrinsics,
                           run_initialization, select_training_images)


def make_training_data(root):
    prepared = root / "data/prepared/DL3DV-2"
    frames = []
    for index in range(12):
        split = "test" if index in (0, 8) else "validation" if index == 4 else "train"
        name = f"{index:05d}.png"
        path = prepared / split / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), (index, 30, 50)).save(path)
        frames.append({"image_name": name, "split": split, "processed_path": f"{split}/images/{name}",
                       "processed_sha256": sha256(path)})
    manifest = {"scene": "DL3DV-2", "protocol_hash": "test_protocol",
                "smoke8_images": [f["image_name"] for f in frames if f["split"] == "train"][:8], "frames": frames}
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    # Deliberately invalid: the initializer must never read this file.
    (prepared / "eval_reference.json").write_text("DO NOT READ REFERENCE DATA")
    (root / "configs").mkdir()
    (root / "configs/part1.json").write_text(json.dumps({"seed": 2026}))
    return prepared, manifest


class InitializeTests(unittest.TestCase):
    def test_extra_scene_aliases_do_not_change_existing_scene_names(self):
        self.assertEqual(canonical_scene("Dl3dv-2"), "DL3DV-2")
        self.assertEqual(canonical_scene("ROOM"), "room")
        self.assertEqual(canonical_scene("MipNeRF360-garden"), "garden")
        with self.assertRaisesRegex(ValueError, "Unknown scene"):
            canonical_scene("../room")

    def test_explicit_seed_config_keeps_base_config_and_binds_reuse_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, manifest = make_training_data(root)
            original_hash = sha256(root / "configs/part1.json")
            prepared.rename(prepared.parent / "room")
            manifest["scene"] = "room"
            (prepared.parent / "room/manifest.json").write_text(json.dumps(manifest))
            extra_config = root / "configs/seed_2027.json"
            extra_config.write_text(json.dumps({"seed": 2027}))
            output = root / "runs/extensions/room/seed_2027"
            with patch("p4.initialize.initialize_colmap", side_effect=self.fake_colmap) as initializer:
                run_initialization("colmap", "mipnerf360-room", output, root=root, config_path=extra_config)
                self.assertEqual(initializer.call_args.kwargs["seed"], 2027)
            saved = json.loads((output / "dataset/manifest.json").read_text())
            self.assertEqual(saved["scene"], "room")
            self.assertEqual(saved["seed"], 2027)
            self.assertEqual(saved["config_sha256"], sha256(extra_config))
            self.assertEqual(sha256(root / "configs/part1.json"), original_hash)
            with patch("p4.initialize.initialize_colmap", side_effect=AssertionError("reuse should not rerun")):
                run_initialization("colmap", "room", output, root=root, config_path=extra_config)
            with self.assertRaisesRegex(ValueError, "config SHA-256 differs"):
                run_initialization("colmap", "room", output, root=root)

    def test_native_option_enums_are_losslessly_serialized_as_strict_json(self):
        class Normalization:
            # pybind enum instances expose name/value without deriving Enum.
            name = "L1_ROOT"
            value = 2

        class Device(Enum):
            cpu = 0

        class NestedOptions:
            def todict(self):
                return {"normalization": Normalization(), "threshold": np.float32(0.5)}

        source = {"sift": NestedOptions(), "device": Device.cpu,
                  "values": (np.int64(8192), float("inf")), "matrix": np.eye(2)}
        safe = json_safe_options(source)
        roundtrip = json.loads(json.dumps(safe, allow_nan=False))
        self.assertEqual(roundtrip["sift"]["normalization"]["name"], "L1_ROOT")
        self.assertEqual(roundtrip["sift"]["normalization"]["value"], 2)
        self.assertTrue(roundtrip["sift"]["normalization"]["enum_type"].endswith(".Normalization"))
        self.assertEqual(roundtrip["device"]["value"], 0)
        self.assertEqual(roundtrip["values"], [8192, {"nonfinite_float": "+inf"}])
        self.assertEqual(roundtrip["matrix"], [[1., 0.], [0., 1.]])
        with self.assertRaisesRegex(TypeError, "Unsupported native option value"):
            json_safe_options(object())

    def test_selection_rejects_held_out_manifest_and_mutated_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, manifest = make_training_data(root)
            _, _, images = select_training_images(root / "data/prepared", "Dl3dv-2", True)
            self.assertEqual(len(images), 8)
            self.assertTrue(all(p.parent.parent.name == "train" for p in images))
            manifest["smoke8_images"][0] = "00000.png"
            (prepared / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "held-out"):
                select_training_images(root / "data/prepared", "DL3DV-2", True)
            manifest["smoke8_images"][0] = "00001.png"
            (prepared / "manifest.json").write_text(json.dumps(manifest))
            images[0].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                select_training_images(root / "data/prepared", "DL3DV-2", True)

    def test_vggt_crop_resize_and_mixed_padding_intrinsics_round_trip(self):
        traces = preprocessing_trace([(512, 341), (200, 400)], "vggt")
        self.assertEqual(traces[0]["resized_size"], [518, 350])
        self.assertEqual(traces[0]["pad_left_top"], [0, 84])
        self.assertEqual(traces[1]["crop_after_top"], 259)
        self.assertEqual(traces[0]["model_size"], [518, 518])
        original = np.array([[400., 0, 247.5], [0, 405., 169.3], [0, 0, 1]])
        for trace in traces:
            model_k = np.asarray(trace["affine_integer_centers"]) @ original
            recovered = restore_intrinsics(model_k, trace)
            expected = original.copy()
            expected[:2, 2] += .5
            np.testing.assert_allclose(recovered, expected)

    def test_omega_balanced_and_extreme_aspect_geometry(self):
        traces = preprocessing_trace([(512, 341), (1000, 200)], "vggt_omega")
        self.assertEqual(traces[0]["resized_size"], [512, 336])
        self.assertEqual(traces[1]["crop_before_xywh"], [300, 0, 400, 200])
        self.assertEqual(traces[1]["resized_size"], [592, 288])
        for trace in traces:
            affine = np.asarray(trace["affine_integer_centers"])
            left, top, _, _ = trace["crop_before_xywh"]
            # Cropped image upper-left boundary -0.5 becomes resized boundary -0.5 plus pad.
            xy = affine @ [left-.5, top-.5, 1]
            np.testing.assert_allclose(xy[:2], np.asarray(trace["pad_left_top"])-.5)
        with self.assertRaises(ValueError):
            preprocessing_trace([(256, 256)], "vggt_omega", 512)

    def test_dense_unprojection_retains_full_k_and_filters_padded_invalid_points(self):
        n, h, w = 3, 4, 5
        traces = [{"source_size": [w, h], "model_size": [w, h], "valid_model_rect_xywh": [1, 1, 3, 2],
                   "affine_integer_centers": np.eye(3).tolist()} for _ in range(n)]
        depth = np.full((n, h, w), 2., dtype=np.float32)
        depth[0, 1, 1] = np.nan
        depth[1, 1, 1] = -1
        confidence = np.arange(n*h*w).reshape(n, h, w).astype(np.float32)
        k = np.repeat(np.array([[[10., 0, 1.2], [0, 11., 1.7], [0, 0, 1]]]), n, axis=0)
        poses = np.repeat(np.eye(4)[None], n, axis=0)
        colors = np.ones((n, h, w, 3), dtype=np.float32)*.5
        names = [f"{i}.png" for i in range(n)]
        model, report = dense_predictions_to_model(names, traces, poses, k, depth, confidence, colors,
                                                  percentile=0, max_points=7, seed=42)
        self.assertEqual(report["eligible_points"], 16)
        self.assertEqual(len(model.points3D), 7)
        self.assertEqual(len(model.images), 3)
        self.assertAlmostEqual(model.cameras[1].K[0, 2], 1.7)
        self.assertAlmostEqual(model.cameras[1].K[1, 2], 2.2)
        xyz = np.stack([point.xyz for point in model.points3D.values()])
        xy, z = project_points(xyz, poses[0], model.cameras[1].K)
        self.assertTrue(np.all((xy[:, 0] >= 1.5-1e-8) & (xy[:, 0] <= 3.5+1e-8)))
        self.assertTrue(np.all((xy[:, 1] >= 1.5-1e-8) & (xy[:, 1] <= 2.5+1e-8)))
        np.testing.assert_allclose(z, 2)
        again, _ = dense_predictions_to_model(names, traces, poses, k, depth, confidence, colors,
                                               percentile=0, max_points=7, seed=42)
        np.testing.assert_array_equal(xyz, np.stack([p.xyz for p in again.points3D.values()]))

    @staticmethod
    def fake_colmap(image_dir, work, threads, timing, matching, seed=2026, camera_model="PINHOLE"):
        names = sorted(p.name for p in image_dir.glob("*.png"))
        model = ColmapModel()
        model.cameras[1] = ColmapCamera(1, 32, 24, np.array([[30., 0, 15.2], [0, 31, 11.3], [0, 0, 1]]))
        for i, name in enumerate(names[:3], 1):
            pose = np.eye(4)
            pose[0, 3] = i
            model.images[i] = ColmapImage(i, 1, name, pose)
        model.points3D[1] = ColmapPoint(1, np.array([0, 0, 2]), np.array([1, 2, 3]))
        return model, {"device": "cpu", "camera_model": camera_model}

    def test_colmap_camera_prior_is_explicit_and_prevents_cross_prior_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_training_data(root)
            default_hash = sha256(root / "configs/part1.json")
            config = root / "configs/simple_pinhole.json"
            config.write_text(json.dumps({"seed": 2026, "colmap": {"camera_model": "SIMPLE_PINHOLE"}}))
            output = root / "runs/simple_pinhole"
            with patch("p4.initialize.initialize_colmap", side_effect=self.fake_colmap) as initializer:
                run_initialization("colmap", "DL3DV-2", output, root=root, config_path=config)
            self.assertEqual(initializer.call_args.kwargs["camera_model"], "SIMPLE_PINHOLE")
            manifest = json.loads((output / "dataset/manifest.json").read_text())
            self.assertEqual(manifest["initialization_options"]["colmap_camera_model"], "SIMPLE_PINHOLE")
            self.assertFalse(manifest["reference_pose_or_K_used"])
            self.assertEqual(sha256(root / "configs/part1.json"), default_hash)
            with self.assertRaisesRegex(ValueError, "camera-model options differ"):
                run_initialization("colmap", "DL3DV-2", output, root=root, config_path=config,
                                   colmap_camera_model="PINHOLE")
            with patch("p4.initialize.initialize_colmap", side_effect=AssertionError("reuse should not rerun")):
                run_initialization("colmap", "DL3DV-2", output, root=root, config_path=config)

    def test_legacy_initializer_receipt_can_only_reuse_original_pinhole_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_training_data(root)
            output = root / "runs/legacy"
            with patch("p4.initialize.initialize_colmap", side_effect=self.fake_colmap):
                run_initialization("colmap", "DL3DV-2", output, root=root)
            manifest_path = output / "dataset/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            del manifest["initialization_options"]["colmap_camera_model"]
            manifest_path.write_text(json.dumps(manifest))
            receipt_path = output / "init_complete.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["dataset_manifest_sha256"] = sha256(manifest_path)
            receipt_path.write_text(json.dumps(receipt))
            with patch("p4.initialize.initialize_colmap", side_effect=AssertionError("reuse should not rerun")):
                run_initialization("colmap", "DL3DV-2", output, root=root)
            with self.assertRaisesRegex(ValueError, "camera-model options differ"):
                run_initialization("colmap", "DL3DV-2", output, root=root, colmap_camera_model="SIMPLE_PINHOLE")

    def test_colmap_camera_prior_rejects_distortion_or_ignored_neural_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_training_data(root)
            with self.assertRaisesRegex(ValueError, "PINHOLE or SIMPLE_PINHOLE"):
                run_initialization("colmap", "DL3DV-2", root / "runs/invalid", root=root,
                                   colmap_camera_model="OPENCV")
            with self.assertRaisesRegex(ValueError, "only applies to COLMAP"):
                run_initialization("vggt", "DL3DV-2", root / "runs/invalid", root=root,
                                   colmap_camera_model="SIMPLE_PINHOLE")
            self.assertFalse((root / "runs/invalid").exists())

    def test_reuse_rejects_changed_config_and_runtime_matching_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_training_data(root)
            output = root / "runs/test"
            with patch("p4.initialize.initialize_colmap", self.fake_colmap):
                run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root)
            with self.assertRaisesRegex(ValueError, "matching/threads/seed"):
                run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root, threads=8)
            with self.assertRaisesRegex(ValueError, "matching/threads/seed"):
                run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root, colmap_matching="sequential")
            (root / "configs/part1.json").write_text(json.dumps({"seed": 2027}))
            with self.assertRaisesRegex(ValueError, "config SHA-256 differs"):
                run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root)

    def test_reuse_checks_each_output_rgb_and_exact_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_training_data(root)
            output = root / "runs/test"
            with patch("p4.initialize.initialize_colmap", self.fake_colmap):
                run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root)
            extra = output / "dataset/images/extra.png"
            Image.new("RGB", (32, 24)).save(extra)
            with self.assertRaisesRegex(ValueError, "membership changed"):
                run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root)
            extra.unlink()
            changed = output / "dataset/images/00001.png"
            changed.unlink()  # Break the hardlink before mutating the output copy.
            Image.new("RGB", (32, 24)).save(changed)
            with self.assertRaisesRegex(ValueError, "RGB hash mismatch"):
                run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root)

    def test_vendor_requires_lock_matching_head_and_clean_tracked_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vendor = root / "vendor/vggt"
            vendor.mkdir(parents=True)
            (root / "configs").mkdir()
            subprocess.run(["git", "init", "-q", str(vendor)], check=True)
            code = vendor / "model.py"
            code.write_text("VALUE = 1\n")
            subprocess.run(["git", "-C", str(vendor), "add", "model.py"], check=True)
            subprocess.run(["git", "-C", str(vendor), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                            "commit", "-qm", "fixture"], check=True)
            commit = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
            lock = root / "configs/vendor-lock.json"
            with self.assertRaisesRegex(RuntimeError, "vendor-lock"):
                _vendor("vggt", root)
            lock.write_text(json.dumps({"vggt": {"commit": "0"*40}}))
            with self.assertRaisesRegex(RuntimeError, "commit drift"):
                _vendor("vggt", root)
            lock.write_text(json.dumps({"vggt": {"commit": commit}}))
            self.assertEqual(_vendor("vggt", root)["commit"], commit)
            code.write_text("VALUE = 2\n")
            for staged in (False, True):
                if staged:
                    subprocess.run(["git", "-C", str(vendor), "add", "model.py"], check=True)
                with self.subTest(staged=staged), self.assertRaisesRegex(RuntimeError, "source is modified"):
                    _vendor("vggt", root)

    def test_success_exports_audited_partial_registration_and_no_reference_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_training_data(root)
            output = root / "runs/test"
            with patch("p4.initialize.initialize_colmap", self.fake_colmap):
                complete = run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root)
            self.assertEqual(complete["registered_frames"], 3)
            self.assertEqual(complete["input_frames"], 8)
            self.assertEqual(len(complete["missing_names"]), 5)
            self.assertTrue((output / "dataset/sparse/0/cameras.txt").is_file())
            manifest = json.loads((output / "dataset/manifest.json").read_text())
            self.assertEqual(manifest["split"], "train")
            self.assertEqual(len(manifest["frames"]), 8)
            self.assertEqual(len(manifest["input_names"]), 8)
            self.assertEqual(len(list((output / "dataset/images").glob("*.png"))), 8)
            self.assertFalse(manifest["reference_pose_or_K_used"])
            self.assertNotIn("00000.png", [f["name"] for f in manifest["frames"]])
            self.assertEqual(run_initialization("colmap", "DL3DV-2", output, diagnostic=True, root=root), complete)

    def test_oom_is_recorded_without_reducing_frames_or_marking_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_training_data(root)
            output = root / "runs/oom"
            with patch("p4.initialize.initialize_neural", side_effect=RuntimeError("CUDA out of memory")):
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    run_initialization("vggt", "DL3DV-2", output, diagnostic=False, root=root)
            failure = json.loads((output / "init_failed.json").read_text())
            self.assertTrue(failure["out_of_memory"])
            self.assertEqual(failure["input_frames"], 9)
            self.assertFalse(failure["frames_were_automatically_reduced"])
            self.assertFalse((output / "init_complete.json").exists())


if __name__ == "__main__":
    unittest.main()
