"""Meaningful CPU contracts for training isolation and native-to-COLMAP bridge."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from p4.common import atomic_json, load_json, sha256
from p4.data import split_for_index
from p4.geometry import Sim3, invert_pose, project_points, transform_w2c
from p4.part2.pipeline import (config, select_frames, prepare, verify_input, metadata_cameras, leaf_points, export,
                               validate_native, build_stages, verify_smoke_gate)
from p4.part2.evaluation import evaluate, compare
from p4.train import validate_training_dataset


def manifest_without_rgb(scene, count):
    return {"scene": scene, "protocol_hash": "synthetic", "frames": [
        {"image_name": f"{i:05d}.png", "original_index": i, "split": split_for_index(i),
         "processed_path": f"{split_for_index(i)}/images/{i:05d}.png", "processed_size": [32, 24]}
        for i in range(count)]}


def hierarchy():
    return SimpleNamespace(points=np.array([[0., 0., 4.], [1., 0., 4.], [2., 0., 4.], [3., 0., 4.]]),
                           point_data={"f_dc_0": np.zeros(4), "f_dc_1": np.zeros(4), "f_dc_2": np.zeros(4),
                                       "opacity": np.array([2., 2., 2., -40.]), "child_0": np.array([-1, -1, 0, -1]),
                                       "child_1": np.array([-1, -1, 1, -1])})


class Part2Tests(unittest.TestCase):
    def test_sparse_uses_original_indices_and_excludes_both_holdouts(self):
        for scene, count, expected, stride in (("Waymo-405841", 199, 20, 10), ("DL3DV-2", 306, 11, 30), ("Re10k-1", 279, 10, 30)):
            selected = select_frames(manifest_without_rgb(scene, count), "sparse")
            self.assertEqual(len(selected), expected)
            self.assertEqual([f["original_index"] for f in selected], list(range(1, count, stride)))
            self.assertTrue(all(f["split"] == "train" for f in selected))

    def test_bad_offset_is_rejected_rather_than_silently_dropping_holdout(self):
        cfg = config()
        cfg["scenes"]["Waymo-405841"]["offset"] = 0
        with self.assertRaisesRegex(ValueError, "intersects held-out"):
            select_frames(manifest_without_rgb("Waymo-405841", 199), "sparse", cfg)

    def test_input_only_rgb_and_integrity_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared, manifest = self.make_prepared(Path(tmp))
            # Deliberately unreadable reference: preparation must not open it.
            (prepared / "eval_reference.json").write_text("NOT JSON; RECONSTRUCTION MUST NOT READ THIS")
            out = Path(tmp) / "sparse"
            receipt = prepare(prepared, out, "sparse")
            self.assertEqual([f["original_index"] for f in receipt["frames"]], [1, 31, 61])
            self.assertEqual(set(p.name for p in (out / "input").iterdir()), {"images"})
            prepare(prepared, out, "sparse")  # Identical preparation is idempotent.
            (out / "input/sparse").mkdir()
            with self.assertRaisesRegex(ValueError, "only images"):
                verify_input(out)

    def test_camera_pose_scale_and_integer_to_colmap_conversion(self):
        protocol = {"frames": [{"name": "f.png", "size": [32, 24]}]}
        pose = np.eye(4)
        pose[:3, 3] = [3., 1., -.5]
        metadata = {"config": {"width": 32, "height": 24, "f": 23.},
                    "keyframes": [{"info": {"name": "f.png", "is_test": False}, "Rt": pose.tolist(), "f": 23.}]}
        model = metadata_cameras(metadata, protocol)
        point = np.array([[.2, .3, 5.]])
        estimated_pixel, depth = project_points(point, model.images[1].w2c, model.cameras[1].K)
        camera = point @ pose[:3, :3].T + pose[:3, 3]
        integer_pixel = 23 * camera[:, :2] / camera[:, 2:] + [[15.5, 11.5]]
        np.testing.assert_allclose(estimated_pixel - .5, integer_pixel)
        np.testing.assert_allclose(model.images[1].w2c, pose)
        np.testing.assert_allclose(depth, camera[:, 2])
        metadata["keyframes"][0]["info"]["gt_Rt"] = pose.tolist()
        with self.assertRaisesRegex(ValueError, "reference data"):
            metadata_cameras(metadata, protocol)

    def test_hierarchy_parents_and_low_opacity_are_not_bridge_points(self):
        h = hierarchy()
        xyz, rgb, receipt = leaf_points(h.points, h.point_data)
        np.testing.assert_equal(xyz, h.points[:2])
        self.assertEqual(receipt["eligible_leaf_points"], 2)
        np.testing.assert_equal(rgb, np.full((2, 3), 128, dtype=np.uint8))
        p1, _, _ = leaf_points(h.points, h.point_data, max_points=1, seed=9)
        p2, _, _ = leaf_points(h.points, h.point_data, max_points=1, seed=9)
        np.testing.assert_equal(p1, p2)

    def make_prepared(self, root):
        prepared = root / "prepared"
        manifest = manifest_without_rgb("DL3DV-2", 64)
        refs = []
        similarity = Sim3(2.1, np.eye(3), np.array([4., 2., -1.]))
        for frame in manifest["frames"]:
            path = prepared / frame["processed_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 24), (20, 60, 80)).save(path)
            frame["processed_sha256"] = sha256(path)
            i = frame["original_index"]
            pose = np.eye(4)
            pose[:3, 3] = [np.sin(i / 10), np.cos(i / 10), i / 30]
            reference_pose = invert_pose(transform_w2c(pose, similarity))
            refs.append({**{key: frame[key] for key in ("image_name", "original_index", "split", "processed_path")},
                         "c2w": reference_pose.tolist(), "K_processed": [[23., 0, 12.], [0, 22., 8.], [0, 0, 1]],
                         "distortion_processed": [0] * 5})
        atomic_json(prepared / "eval_reference.json", {"schema_version": 1, "scene": "DL3DV-2", "protocol_hash": "synthetic",
                    "pose_convention_verified": True, "pose_convention_unverified": False,
                    "pose_convention": "camera_to_world_opencv", "pixel_coordinates": "integer_pixel_centers",
                    "reference_kind": "synthetic", "frames": refs})
        manifest["eval_reference_sha256"] = sha256(prepared / "eval_reference.json")
        atomic_json(prepared / "manifest.json", manifest)
        return prepared, manifest

    def fake_native(self, prepared, out, setting, drop=None):
        protocol = prepare(prepared, out, setting)
        keyframes = []
        for frame in protocol["frames"]:
            if frame["name"] == drop:
                continue
            i = frame["original_index"]
            pose = np.eye(4)
            pose[:3, 3] = [np.sin(i / 10), np.cos(i / 10), i / 30]
            keyframes.append({"info": {"name": frame["name"], "is_test": False}, "Rt": pose.tolist(), "f": 23.})
        atomic_json(out / "model/metadata.json", {"config": {"width": 32, "height": 24, "f": 23}, "keyframes": keyframes})
        (out / "model/hierarchy.ply").write_bytes(b"SYNTHETIC CPU TEST ONLY")
        atomic_json(out / "native_complete.json", {"status": "complete", "protocol_hash": protocol["protocol_hash"],
                    "elapsed_seconds": 1., "model_sha256": {n: sha256(out / "model" / n) for n in ("metadata.json", "hierarchy.ply")}})
        with patch.dict("sys.modules", {"meshio": SimpleNamespace(read=lambda path: hierarchy())}):
            return export(out)

    def test_bridge_consumable_by_standard_gs_with_missing_registration_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, _ = self.make_prepared(root)
            out = root / "sparse"
            receipt = self.fake_native(prepared, out, "sparse", drop="00031.png")
            model, fingerprint = validate_training_dataset(out / "dataset")
            self.assertEqual(receipt["registered_frames"], 2)
            self.assertEqual(receipt["attempted_frames"], 3)
            self.assertEqual(receipt["missing_names"], ["00031.png"])
            self.assertEqual(fingerprint, receipt["dataset_fingerprint"])
            self.assertEqual(len(model.points3D), 2)
            manifest = load_json(out / "dataset/manifest.json")
            self.assertEqual(manifest["pose_source"], "i3dgs_estimated")
            self.assertFalse(manifest["reference_poses_used"])
            (out / "model/hierarchy.ply").write_bytes(b"CHANGED")
            with self.assertRaisesRegex(ValueError, "changed since completion"):
                validate_native(out)

    def test_evaluator_global_alignment_and_model_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, _ = self.make_prepared(root)
            out = root / "sparse"
            self.fake_native(prepared, out, "sparse")
            captured = []
            class FakeEvaluator:
                def __init__(self, model):
                    captured.append(model)
                def frame(self, target, rgb):
                    captured.append(target)
                    return rgb.copy(), {"mse": .01, "ssim": .9, "lpips_alex": .1, "render_seconds": .001}
            result = evaluate(prepared, out, "test", FakeEvaluator)
            self.assertEqual(captured[0], out / "model")
            self.assertEqual(result["rendered_model"], "original_i3dgs_hierarchy")
            self.assertFalse(result["per_frame_alignment"])
            self.assertFalse(result["part3_bridge_model_used"])
            self.assertAlmostEqual(result["alignment"]["estimated_to_reference"]["scale"], 2.1)
            self.assertEqual(result["alignment"]["fit_image_names"], ["00001.png", "00031.png", "00061.png"])
            np.testing.assert_allclose(np.array(captured[1]["K_colmap"]), [[23, 0, 12.5], [0, 22, 8.5], [0, 0, 1]])
            self.assertEqual(evaluate(prepared, out, "test", FakeEvaluator), result)

    def test_paired_ate_uses_identical_sparse_correspondences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, _ = self.make_prepared(root)
            self.fake_native(prepared, root / "full", "full")
            self.fake_native(prepared, root / "sparse", "sparse")
            result = compare(prepared, root)
            self.assertEqual(result["common_registered_names"], ["00001.png", "00031.png", "00061.png"])
            self.assertEqual(result["metrics"]["full"]["fit_names"], result["metrics"]["sparse"]["fit_names"])
            self.assertLess(result["metrics"]["sparse"]["ate_rmse"], 1e-10)

    def test_evaluation_cache_rejects_renderer_changes_and_diagnostic_relabel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, _ = self.make_prepared(root)
            out = root / "sparse"
            self.fake_native(prepared, out, "sparse")
            class FakeEvaluator:
                def __init__(self, model):
                    pass
                def frame(self, target, rgb):
                    return rgb.copy(), {"mse": .01, "ssim": .9, "lpips_alex": .1, "render_seconds": .001}
            result = evaluate(prepared, out, "test", FakeEvaluator)
            changed = copy.deepcopy(config())
            changed["evaluation"]["render_tau"] = .5
            with patch("p4.part2.evaluation.config", return_value=changed):
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    evaluate(prepared, out, "test", FakeEvaluator)
            original_sha256 = sha256
            def changed_implementation(path):
                if Path(path).as_posix().endswith("p4/part2/evaluation.py"):
                    return "changed implementation"
                return original_sha256(path)
            with patch("p4.part2.evaluation.sha256", side_effect=changed_implementation):
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    evaluate(prepared, out, "test", FakeEvaluator)
            result["diagnostic"] = True
            atomic_json(out / "evaluation/test/summary.json", result)
            with self.assertRaisesRegex(ValueError, "different inputs"):
                evaluate(prepared, out, "test", FakeEvaluator)

    def test_stage_graph_has_no_omega_dependency_or_unbounded_restart(self):
        stages = build_stages()
        names = {s["name"] for s in stages}
        self.assertEqual(len(names), len(stages))
        for stage in stages:
            self.assertLessEqual(len(stage["name"]), 48)
            self.assertTrue(set(stage["depends"]) <= names)
            self.assertNotIn("omega", str(stage).lower())
            self.assertEqual(stage["max_attempts"], 1)
            self.assertEqual(stage["retry_statuses"], [])
            self.assertFalse(stage.get("formal") and stage.get("prefer_debug"))
        smoke_runs = [s for s in stages if s["name"].startswith("p2_run_") and s.get("prefer_debug")]
        self.assertEqual(len(smoke_runs), 1)
        self.assertEqual(smoke_runs[0]["time"], "00:25:00")
        self.assertLess(config()["smoke"]["max_seconds"] + config()["smoke"]["termination_grace_seconds"], 25 * 60)
        formal_runs = [s for s in stages if s["name"].startswith("p2_run_") and s.get("formal")]
        self.assertTrue(all(any(r["path"].endswith("gpu_smoke_verified.json") for r in s["requires"]) for s in formal_runs))

    def test_formal_runtime_fails_closed_before_gpu_smoke(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as tmp, patch("p4.part2.pipeline.ROOT", Path(tmp)), patch("p4.part2.pipeline.config", return_value=cfg):
            with self.assertRaisesRegex(RuntimeError, "GPU smoke validation is pending"):
                verify_smoke_gate()


if __name__ == "__main__":
    unittest.main()
