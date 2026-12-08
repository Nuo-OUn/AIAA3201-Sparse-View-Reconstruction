"""High-risk CPU contracts: sparse isolation, geometry, zero weights and closure."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from p4.common import atomic_json, load_json, sha256
from p4.geometry import ColmapCamera, ColmapImage, ColmapModel, ColmapPoint, write_colmap_text, invert_pose
from p4.part3 import (check_files, config, digest, immutable_inputs, interpolate_pose,
                     normalized_weighted_error, query_views, supported_confidence,
                     validate_round_parent, validate_sparse)
from p4.part3.plan import build_stages
from p4.part3.trainer import read_pseudo, weighted_loss
from p4.part3.views import generate_round, warp_reference


def sparse_fixture(folder):
    folder = Path(folder)
    (folder / "images").mkdir(parents=True)
    k = np.array([[15., 0, 8.], [0, 15., 8.], [0, 0, 1.]])
    second = np.eye(4)
    second[0, 3] = -1
    model = ColmapModel({1: ColmapCamera(1, 16, 16, k)},
                        {1: ColmapImage(1, 1, "train01.png", np.eye(4)),
                         2: ColmapImage(2, 1, "train31.png", second)},
                        {1: ColmapPoint(1, np.array([0., 0., 3.]), np.array([128, 128, 128]))})
    frames = []
    for name, index in [("train01.png", 1), ("train31.png", 31)]:
        Image.new("RGB", (16, 16), (100, 100, 100)).save(folder / "images" / name)
        frames.append({"name": name, "sha256": sha256(folder / "images" / name), "original_index": index})
    write_colmap_text(folder / "sparse/0", model)
    manifest = {"schema_version": 1, "split": "train", "part": "part2", "setting": "sparse", "method": "i3dgs",
                "pose_source": "i3dgs_estimated", "geometry_source": "i3dgs_hierarchy_leaf_centers",
                "reference_poses_used": False, "source_manifest_sha256": "a" * 64,
                "source_part2_protocol_hash": "b" * 64, "frames": frames}
    atomic_json(folder / "manifest.json", manifest)
    return model, manifest


class Part3Tests(unittest.TestCase):
    def test_sparse_bridge_rejects_full_and_extra_test_rgb(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            _, manifest = sparse_fixture(folder)
            validate_sparse(folder)
            manifest["setting"] = "full"
            atomic_json(folder / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "sparse"):
                validate_sparse(folder)
            manifest["setting"] = "sparse"
            atomic_json(folder / "manifest.json", manifest)
            Image.new("RGB", (16, 16)).save(folder / "images/test.png")
            with self.assertRaisesRegex(ValueError, "extra"):
                validate_sparse(folder)

    def test_so3_interpolation_and_distinct_round_queries(self):
        left = np.eye(4)
        right_c2w = np.eye(4)
        right_c2w[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        right_c2w[0, 3] = 2.
        midpoint = invert_pose(interpolate_pose(left, invert_pose(right_c2w), .5))
        np.testing.assert_allclose(midpoint[:3, 3], [1, 0, 0])
        np.testing.assert_allclose(midpoint[:3, :3] @ midpoint[:3, :3].T, np.eye(3), atol=1e-8)
        self.assertAlmostEqual(midpoint[0, 0], np.sqrt(.5))
        with tempfile.TemporaryDirectory() as temp:
            model, manifest = sparse_fixture(temp)
            a = query_views(model, manifest, 3, 1)
            b = query_views(model, manifest, 3, 2)
            self.assertFalse({row["fraction"] for row in a} & {row["fraction"] for row in b})
            self.assertTrue(all(row["references"] == ["train01.png", "train31.png"] for row in a + b))

    def test_geometry_confidence_has_no_unsupported_signal(self):
        h, w = 12, 16
        k = np.array([[12., 0, 8.], [0, 12., 6.], [0, 0, 1.]])
        image, depth, alpha = np.full((h, w, 3), .4), np.full((h, w), 3.), np.ones((h, w))
        ref = {"rgb": image.copy(), "depth": depth.copy(), "alpha": alpha.copy(), "K": k, "w2c": np.eye(4)}
        np.testing.assert_allclose(supported_confidence(image, depth, alpha, k, np.eye(4), [ref]), 1, atol=1e-6)
        ref["depth"][:] = 30
        self.assertFalse(np.any(supported_confidence(image, depth, alpha, k, np.eye(4), [ref])))
        self.assertIsNone(normalized_weighted_error(image, np.zeros((h, w))))
        weights = np.zeros((h, w)); weights[0, 0] = .25
        self.assertAlmostEqual(normalized_weighted_error(image, weights), .4)

    def test_reference_reprojection_preserves_integer_and_half_pixel_conventions(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV not installed")
        rgb = np.arange(8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3)
        k = np.array([[6., 0, 4.1], [0, 7., 3.7], [0, 0, 1.]])
        actual, valid = warp_reference(rgb, k, k, 8, 8)
        np.testing.assert_allclose(actual, rgb)
        self.assertTrue(valid.all())

    def test_closed_loop_rejects_stale_r0_for_second_round(self):
        cfg = config()
        validate_round_parent(1, "C2", cfg["r0_iterations"], cfg)
        validate_round_parent(2, "C2", cfg["r0_iterations"] + cfg["round_iterations"], cfg)
        with self.assertRaisesRegex(ValueError, "R0 -> R1"):
            validate_round_parent(2, "C2", cfg["r0_iterations"], cfg)
        validate_round_parent(2, "C3", cfg["r0_iterations"], cfg)

    def test_immutable_provenance_and_file_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            immutable_inputs(root, {"parent": "R0hash"})
            immutable_inputs(root, {"parent": "R0hash"})
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                immutable_inputs(root, {"parent": "R1hash"})
            path = root / "rgb.png"
            path.write_bytes(b"first")
            files = {"rgb.png": sha256(path)}
            check_files(root, files)
            path.write_bytes(b"second")
            with self.assertRaisesRegex(ValueError, "modified"):
                check_files(root, files)

    def test_zero_weight_torch_loss_and_rejected_pixels_have_no_gradient(self):
        import torch
        prediction = torch.full((3, 16, 16), .5, requires_grad=True)
        target = torch.zeros_like(prediction)
        weights = torch.zeros(16, 16)
        def window(size, channels):
            x = torch.arange(size, dtype=torch.float32) - size // 2
            g = torch.exp(-x.square() / (2 * 1.5 ** 2)); g /= g.sum()
            return (g[:, None] * g[None, :])[None, None].repeat(channels, 1, 1, 1)
        losses = SimpleNamespace(create_window=window)
        self.assertIsNone(weighted_loss(torch, losses, prediction, target, weights, .2))
        weights[5:7, 5:7] = .5
        result = weighted_loss(torch, losses, prediction, target, weights, .2)
        result.backward()
        self.assertEqual(float(prediction.grad[:, :4].abs().sum()), 0)
        self.assertGreater(float(prediction.grad[:, 5:7, 5:7].abs().sum()), 0)

    def test_stage_graph_has_true_second_round_and_same_step_controls(self):
        stages = build_stages(scenes=["Re10k-1"], seeds=[2026])
        self.assertEqual(len({stage["name"] for stage in stages}), len(stages))
        by_name = {stage["name"]: stage for stage in stages}
        closed = by_name["p3_re10k1_2026_c2r2_render"]["command"]
        opened = by_name["p3_re10k1_2026_c3r2_render"]["command"]
        self.assertIn("runs/part3/Re10k-1/seed2026/C2/R1/checkpoints/latest.pth", closed)
        self.assertIn("runs/part3/Re10k-1/seed2026/R0/checkpoints/latest.pth", opened)
        for stage in stages:
            self.assertLessEqual(len(stage["name"]), 48)
            self.assertFalse(stage["formal"] and stage["prefer_debug"])
            self.assertLessEqual(stage["max_attempts"], 3)
            for dep in stage["depends"]:
                self.assertIn(dep, by_name)
        c0 = [stage for stage in stages if "_c0" in stage["name"]]
        self.assertEqual(len(c0), 4)
        self.assertTrue(all("_render" not in stage["name"] and "_gen" not in stage["name"] for stage in c0))

    def test_cpu_c5_generation_receipt_and_parent_check_end_to_end(self):
        """Synthetic renders exercise the real artifact pipeline without a GPU claim."""
        cfg = config()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rendered, generated = root / "rendered", root / "generated"
            rendered.mkdir()
            k = [[12., 0, 8.], [0, 12., 8.], [0, 0, 1.]]
            for name in ("render.png", "ref0.png", "ref1.png"):
                Image.new("RGB", (16, 16), (100, 100, 100)).save(rendered / name)
            for name in ("depth.npy", "ref0_depth.npy", "ref1_depth.npy"):
                np.save(rendered / name, np.full((16, 16), 3, dtype=np.float32))
            for name in ("alpha.npy", "ref0_alpha.npy", "ref1_alpha.npy"):
                np.save(rendered / name, np.ones((16, 16), dtype=np.float32))
            inputs = {"dataset_fingerprint": "f" * 64, "source_part2_protocol_hash": "a" * 64,
                      "parent_checkpoint_sha256": "b" * 64, "parent_iteration": cfg["r0_iterations"],
                      "round": 1, "branch": "C5", "seed": 2026, "config_hash": digest(cfg)}
            view = {"id": "q1_0000", "w2c": np.eye(4).tolist(), "K": k, "width": 16, "height": 16,
                    "fraction": .5, "references": ["train1.png", "train31.png"], "rgb": "render.png",
                    "depth": "depth.npy", "alpha": "alpha.npy", "reference_views": [
                        {"name": f"train{i}.png", "w2c": np.eye(4).tolist(), "K": k, "prefix": f"ref{i}"} for i in (0, 1)]}
            files = {path.name: sha256(path) for path in rendered.iterdir()}
            atomic_json(rendered / "rendered.json", {"status": "complete", "inputs": inputs, "files": files, "views": [view]})
            args = SimpleNamespace(rendered=rendered, output=generated, branch="C5", round=1, seed=2026, max_seconds=60)
            result = generate_round(args, cfg)
            self.assertEqual(result["generated_count"], 1)
            self.assertEqual(result["accepted_count"], 1)
            self.assertEqual(result["diffusion_seconds"], 0.)
            self.assertEqual(generate_round(args, cfg), result)
            fitting = SimpleNamespace(round=1, branch="C5", generated=generated, seed=2026)
            accepted, _ = read_pseudo(fitting, cfg, "b" * 64, "f" * 64)
            self.assertEqual(len(accepted), 1)
            with self.assertRaisesRegex(ValueError, "parent"):
                read_pseudo(fitting, cfg, "c" * 64, "f" * 64)

    def test_default_cost_scope_and_explicit_full_grid_remain_available(self):
        cfg = config()
        scenes = cfg["scenes"] + cfg["extra_scenes"]
        default = build_stages(cfg, scenes=scenes)
        complete = build_stages(cfg, scenes=scenes, full_grid=True)
        self.assertEqual(len(default), 338)
        self.assertEqual(len(complete), 570)
        names = {stage["name"] for stage in default}
        self.assertIn("p3_waymo405841_2028_c3r2_fit", names)
        self.assertIn("p3_re10k1_2027_c5r2_fit", names)
        self.assertNotIn("p3_dl3dv2_2026_c3r2_fit", names)
        self.assertIn("p3_garden_2026_c2r2_fit", names)
        self.assertFalse(any(name.startswith("p3_garden_2027_") for name in names))
        self.assertFalse(any(name.startswith("p3_room_") and "_c5" in name for name in names))
        full_names = {stage["name"] for stage in complete}
        self.assertTrue(names <= full_names)
        self.assertIn("p3_dl3dv2_2026_c3r2_fit", full_names)
        self.assertIn("p3_garden_2028_c5r2_fit", full_names)
        smoke = config("configs/part3_smoke.json")
        self.assertEqual(len(build_stages(smoke, config_path="configs/part3_smoke.json")), 14)
        self.assertEqual(len(build_stages(smoke, config_path="configs/part3_smoke.json", full_grid=True)), 14)


if __name__ == "__main__":
    unittest.main()
