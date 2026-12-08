"""Leakage, coordinate, provenance and complete-coverage evaluation contracts."""
import copy
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from p4.common import atomic_json, load_json, sha256
from p4.evaluate import (
    aggregate_metrics, evaluate, load_verified_reference, prepare_evaluation,
    psnr_from_mse, validate_snapshot,
)
from p4.geometry import (
    ColmapCamera, ColmapImage, ColmapModel, ColmapPoint, Sim3, invert_pose,
    project_points, qvec_to_rotmat, transform_w2c, write_colmap_text,
)
from p4.train import validate_training_dataset
from p4.verify_reference import summarize_verification


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prepared = self.root / "prepared"
        self.dataset = self.root / "method/dataset"
        self.model = self.root / "method/gs"
        self.prepared.mkdir()
        (self.dataset / "images").mkdir(parents=True)
        self.rotation = qvec_to_rotmat([.91, .1, .2, -.1])
        self.similarity = Sim3(2.3, self.rotation, np.array([3., -.7, 1.2]))
        centers = np.array([[0., 0, 0], [1., .1, 0], [0, 1., .1], [1., 1., .2],
                            [.3, .2, .7], [.9, .7, .6], [.5, .3, .9], [.6, .4, 1.]])
        frames, reference_frames, estimated = [], [], {}
        k = np.array([[7., 0, 3.1], [0, 6., 2.3], [0, 0, 1.]])
        for index, center in enumerate(centers):
            name = f"frame_{index:03d}.png"
            split = "train" if index < 5 else "validation" if index == 5 else "test"
            relative = f"{split}/images/{name}"
            image_path = self.prepared / relative
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), (20 + index * 4, 40 + index, 60)).save(image_path)
            frame = {"image_name": name, "original_index": index, "split": split,
                     "processed_path": relative, "processed_size": [8, 6], "processed_sha256": sha256(image_path)}
            frames.append(frame)
            source_c2w = np.eye(4)
            source_c2w[:3, 3] = center
            source_w2c = invert_pose(source_c2w)
            reference_c2w = invert_pose(transform_w2c(source_w2c, self.similarity))
            reference_frames.append({"image_name": name, "original_index": index, "split": split,
                                     "processed_path": relative, "c2w": reference_c2w.tolist(),
                                     "K_processed": k.tolist(), "distortion_processed": [0] * 5})
            if split == "train":
                estimated[index + 1] = ColmapImage(index + 1, 1, name, source_w2c)
                shutil.copyfile(image_path, self.dataset / "images" / name)
        self.reference = {"schema_version": 1, "scene": "synthetic", "protocol_hash": "data_protocol",
                          "pose_convention_verified": True, "pose_convention_unverified": False,
                          "pose_convention": "camera_to_world_opencv", "pixel_coordinates": "integer_pixel_centers",
                          "reference_kind": "synthetic_nonmetric", "frames": reference_frames}
        atomic_json(self.prepared / "eval_reference.json", self.reference)
        self.manifest = {"schema_version": 1, "scene": "synthetic", "protocol_hash": "data_protocol", "frames": frames,
                         "eval_reference_sha256": sha256(self.prepared / "eval_reference.json")}
        atomic_json(self.prepared / "manifest.json", self.manifest)
        camera_k = k.copy()
        camera_k[:2, 2] += .5
        self.colmap = ColmapModel(cameras={1: ColmapCamera(1, 8, 6, camera_k)}, images=estimated,
                                 points3D={1: ColmapPoint(1, np.array([0., 0., 3.]), np.array([90, 80, 70]))})
        write_colmap_text(self.dataset / "sparse/0", self.colmap)
        registered = [im.name for im in estimated.values()]
        atomic_json(self.dataset / "manifest.json", {
            "schema_version": 1, "split": "train", "input_names": registered,
            "frames": [{"name": name, "sha256": sha256(self.dataset / "images" / name)} for name in registered],
            "source_manifest_sha256": sha256(self.prepared / "manifest.json"), "diagnostic": True,
        })
        self.snapshot()

    def snapshot(self):
        self.model.mkdir(parents=True, exist_ok=True)
        _, fingerprint = validate_training_dataset(self.dataset)
        atomic_json(self.model / "run_config.json", {"dataset_fingerprint": fingerprint,
                    "diagnostic": True, "exposure": False, "depth_supervision": False, "antialiasing": False})
        atomic_json(self.model / "training_protocol.json", {"protocol_hash": "training_protocol"})
        folder = self.model / "point_cloud/iteration_200"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "point_cloud.ply").write_bytes(b"mock native PLY; GPU loader is intentionally replaced in unit tests")
        atomic_json(folder / "metadata.json", {"iteration": 200, "active_sh_degree": 0, "protocol_hash": "training_protocol",
                    "ply_sha256": sha256(folder / "point_cloud.ply"), "training_elapsed_seconds": 13.2})

    def replace_reference(self, reference):
        atomic_json(self.prepared / "eval_reference.json", reference)
        self.manifest["eval_reference_sha256"] = sha256(self.prepared / "eval_reference.json")
        atomic_json(self.prepared / "manifest.json", self.manifest)
        initialization = load_json(self.dataset / "manifest.json")
        initialization["source_manifest_sha256"] = sha256(self.prepared / "manifest.json")
        atomic_json(self.dataset / "manifest.json", initialization)

    def test_alignment_uses_training_names_before_heldout_pixels_are_loaded(self):
        with patch("p4.evaluate.Image.open", side_effect=AssertionError("RGB must not be opened during alignment")):
            plan = prepare_evaluation(self.prepared, self.dataset)
        sim = plan["alignment"]["estimated_to_reference"]
        self.assertAlmostEqual(sim["scale"], 2.3, places=12)
        np.testing.assert_allclose(sim["rotation"], self.rotation, atol=1e-12)
        self.assertLess(plan["pose_metrics"]["ate_rmse"], 1e-12)
        self.assertTrue(all(name.startswith("frame_00") and int(name[6:9]) < 5 for name in plan["alignment"]["fit_image_names"]))
        changed = copy.deepcopy(self.reference)
        changed["frames"][-1]["c2w"][0][3] += 1000
        self.replace_reference(changed)
        self.assertEqual(plan["alignment"], prepare_evaluation(self.prepared, self.dataset)["alignment"])

    def test_target_pose_and_half_pixel_intrinsics_preserve_projection(self):
        plan = prepare_evaluation(self.prepared, self.dataset)
        target = plan["targets"][0]
        k = np.asarray(target["K_colmap"])
        np.testing.assert_allclose(k[:2, 2], [3.6, 2.8])
        points = np.array([[.3, .2, 4.], [1., .4, 3.]])
        source_xy, _ = project_points(points, target["model_w2c"], k)
        reference_xy, _ = project_points(self.similarity.apply_points(points), invert_pose(target["reference_c2w"]), k)
        np.testing.assert_allclose(source_xy, reference_xy, atol=1e-12)

    def test_heldout_camera_in_initialization_is_rejected(self):
        self.colmap.images[9] = ColmapImage(9, 1, "frame_006.png", np.eye(4))
        write_colmap_text(self.dataset / "sparse/0", self.colmap)
        with self.assertRaisesRegex(ValueError, "held-out"):
            prepare_evaluation(self.prepared, self.dataset)

    def test_missing_registration_remains_in_denominator(self):
        del self.colmap.images[5]
        write_colmap_text(self.dataset / "sparse/0", self.colmap)
        plan = prepare_evaluation(self.prepared, self.dataset)
        self.assertEqual(plan["pose_metrics"]["registration_rate"], 4 / 5)
        self.assertEqual(plan["pose_metrics"]["missing_names"], ["frame_004.png"])

    def test_ambiguous_reference_requires_hash_bound_train_only_verification(self):
        unknown = copy.deepcopy(self.reference)
        unknown.update(pose_convention_verified=False, pose_convention_unverified=True, pose_convention="UNVERIFIED")
        for frame in unknown["frames"]:
            frame["candidate_c2w_unverified"] = invert_pose(frame.pop("c2w")).tolist()
        self.replace_reference(unknown)
        with self.assertRaisesRegex(ValueError, "unverified"):
            prepare_evaluation(self.prepared, self.dataset)
        evidence = [{"names": [f"frame_{i:03d}.png", f"frame_{j:03d}.png"], "matches": 50,
                     "scores": {"w2c": {"median_sampson_px": .1, "positive_depth_fraction": 1.},
                                "c2w": {"median_sampson_px": 5., "positive_depth_fraction": .2}}}
                    for i, j in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3)]]
        receipt = {"schema_version": 1, "verified": True, "selected_convention": "w2c", "train_rgb_only": True,
                   "reference_sha256": sha256(self.prepared / "eval_reference.json"),
                   "method": "independent_SIFT_RANSAC_Sampson_and_cheirality_v1",
                   "evidence": evidence, "aggregate": summarize_verification(evidence)[0]}
        atomic_json(self.prepared / "reference_verification.json", receipt)
        plan = prepare_evaluation(self.prepared, self.dataset)
        self.assertLess(plan["pose_metrics"]["ate_rmse"], 1e-12)
        self.assertEqual(plan["verification_override"]["selected_convention"], "w2c")
        for mutate in (lambda r: r.update(evidence=r["evidence"][:1]),
                       lambda r: r.update(selected_convention="c2w"),
                       lambda r: r["evidence"].append(copy.deepcopy(r["evidence"][0])),
                       lambda r: r["aggregate"]["w2c"].update(median_sampson_px=.01)):
            changed = copy.deepcopy(receipt)
            mutate(changed)
            atomic_json(self.prepared / "reference_verification.json", changed)
            with self.assertRaisesRegex(ValueError, "verification receipt"):
                prepare_evaluation(self.prepared, self.dataset)
        receipt["evidence"][0]["names"][1] = "frame_006.png"
        atomic_json(self.prepared / "reference_verification.json", receipt)
        with self.assertRaisesRegex(ValueError, "held-out"):
            prepare_evaluation(self.prepared, self.dataset)
        receipt["reference_sha256"] = "0" * 64
        atomic_json(self.prepared / "reference_verification.json", receipt)
        with self.assertRaisesRegex(ValueError, "verification receipt"):
            prepare_evaluation(self.prepared, self.dataset)

    def test_snapshot_integrity_and_dataset_identity_are_checked(self):
        validate_snapshot(self.model, self.dataset, 200)
        ply = self.model / "point_cloud/iteration_200/point_cloud.ply"
        ply.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_snapshot(self.model, self.dataset, 200)
        self.snapshot()
        (self.dataset / "images/frame_000.png").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            validate_snapshot(self.model, self.dataset, 200)

    @staticmethod
    def fake_evaluator(*args):
        class Fake:
            def frame(self, target, rgb):
                mse = float(np.mean((rgb.astype(float) / 255.) ** 2))
                return np.zeros_like(rgb), {"mse": mse, "psnr_db": psnr_from_mse(mse), "psnr_infinite": False,
                                          "ssim": .5, "lpips_alex": .25, "render_seconds": .01}
        return Fake()

    def test_complete_output_reuse_and_tamper_detection(self):
        result = evaluate(self.prepared, self.dataset, self.model, 200, evaluator_factory=self.fake_evaluator)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["metrics"]["frames"], 2)
        self.assertTrue(result["diagnostic"])
        self.assertFalse(result["per_frame_alignment"])
        self.assertEqual(evaluate(self.prepared, self.dataset, self.model, 200,
                                 evaluator_factory=lambda *a: self.fail("Completed evaluation should be reused")), result)
        output = self.model / "evaluation/test/iteration_200"
        self.assertTrue((output / "trajectory.json").is_file())
        self.assertTrue((output / "pose_metrics.json").is_file())
        (output / "renders/frame_006.png").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "render was modified"):
            evaluate(self.prepared, self.dataset, self.model, 200, evaluator_factory=self.fake_evaluator)

    def test_cache_binds_render_settings_snapshot_metadata_and_diagnostic_label(self):
        config_path = self.model / "run_config.json"
        config = load_json(config_path)
        config["diagnostic"] = False
        atomic_json(config_path, config)
        first = evaluate(self.prepared, self.dataset, self.model, 200,
                         evaluator_factory=self.fake_evaluator)
        output = self.model / "evaluation/test/iteration_200/summary.json"
        retained = output.read_bytes()
        self.assertFalse(first["diagnostic"])
        with self.assertRaisesRegex(ValueError, "different inputs"):
            evaluate(self.prepared, self.dataset, self.model, 200, diagnostic=True,
                     evaluator_factory=lambda *a: self.fail("Do not overwrite existing evidence"))
        config["white_background"] = True
        atomic_json(config_path, config)
        with self.assertRaisesRegex(ValueError, "different inputs"):
            evaluate(self.prepared, self.dataset, self.model, 200, evaluator_factory=self.fake_evaluator)
        config.pop("white_background")
        atomic_json(config_path, config)
        metadata_path = self.model / "point_cloud/iteration_200/metadata.json"
        metadata = load_json(metadata_path)
        metadata["active_sh_degree"] = 1
        atomic_json(metadata_path, metadata)
        with self.assertRaisesRegex(ValueError, "different inputs"):
            evaluate(self.prepared, self.dataset, self.model, 200, evaluator_factory=self.fake_evaluator)
        self.assertEqual(output.read_bytes(), retained)

    def test_cache_rejects_changed_implementation_and_requires_new_output(self):
        first = evaluate(self.prepared, self.dataset, self.model, 200,
                         evaluator_factory=self.fake_evaluator)
        self.assertEqual(set(first["inputs"]["implementation_sha256"]),
                         {"p4/evaluate.py", "p4/geometry.py", "p4/train.py", "p4/verify_reference.py"})
        changed = {**first["inputs"]["implementation_sha256"], "p4/train.py": "0" * 64}
        with patch("p4.evaluate.evaluation_source_hashes", return_value=changed):
            with self.assertRaisesRegex(ValueError, "different inputs"):
                evaluate(self.prepared, self.dataset, self.model, 200,
                         evaluator_factory=self.fake_evaluator)
            fresh = evaluate(self.prepared, self.dataset, self.model, 200,
                             output=self.model / "evaluation_repaired",
                             evaluator_factory=self.fake_evaluator)
        self.assertEqual(fresh["inputs"]["implementation_sha256"], changed)
        self.assertEqual(load_json(self.model / "evaluation/test/iteration_200/summary.json"), first)

    def test_failure_keeps_partial_evidence_without_complete_summary(self):
        (self.prepared / "test/images/frame_007.png").write_bytes(b"modified after preprocessing")
        with self.assertRaisesRegex(ValueError, "RGB changed"):
            evaluate(self.prepared, self.dataset, self.model, 200, evaluator_factory=self.fake_evaluator)
        output = self.model / "evaluation/test/iteration_200"
        self.assertFalse((output / "summary.json").exists())
        failure = load_json(output / "failure.json")
        self.assertEqual(failure["completed_frames"], 1)
        self.assertEqual(failure["expected_frames"], 2)

    def test_aggregate_rejects_partial_coverage_and_handles_exact_psnr(self):
        rows = [{"image_name": "a", "mse": .01, "ssim": .7, "lpips_alex": .2},
                {"image_name": "b", "mse": .001, "ssim": .9, "lpips_alex": .1}]
        result = aggregate_metrics(rows, ["a", "b"])
        self.assertAlmostEqual(result["psnr_db"], 25.)
        self.assertAlmostEqual(result["ssim"], .8)
        with self.assertRaisesRegex(ValueError, "coverage"):
            aggregate_metrics(rows[:1], ["a", "b"])
        with self.assertRaisesRegex(ValueError, "coverage"):
            aggregate_metrics(rows + rows[:1], ["a", "b"])
        self.assertTrue(math.isinf(psnr_from_mse(0)))
        rows[0]["mse"] = 0.
        self.assertIsNone(aggregate_metrics(rows, ["a", "b"])["psnr_db"])
        self.assertTrue(aggregate_metrics(rows, ["a", "b"])["psnr_infinite"])


if __name__ == "__main__":
    unittest.main()
