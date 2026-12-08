"""CPU checks for checkpoint safety, protocol isolation and camera sampling."""

import pickle
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from p4.geometry import ColmapCamera, ColmapImage, ColmapModel, ColmapPoint, write_colmap_text
from p4.train import (
    CHECKPOINT_VERSION, _assert_resume_compatible, _atomic_torch_save,
    _restore_gaussian_parameters, make_parser, next_camera_index, set_camera_intrinsics,
    validate_training_dataset,
)
from p4.common import sha256


class TrainAdapterTests(unittest.TestCase):
    def test_sampler_continuation_preserves_future_sequence(self):
        random.seed(34)
        remaining = list(range(7))
        prefix = [next_camera_index(remaining, 7) for _ in range(9)]
        saved = random.getstate(), list(remaining)
        expected = [next_camera_index(remaining, 7) for _ in range(30)]
        random.seed(999)  # Scene construction consumes RNG during restart.
        random.setstate(saved[0])
        remaining = list(saved[1])
        actual = [next_camera_index(remaining, 7) for _ in range(30)]
        self.assertEqual(actual, expected)
        self.assertEqual(len(set(prefix[:7])), 7)

    def test_atomic_checkpoint_keeps_old_file_when_save_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "latest.pth"
            good = SimpleNamespace(save=lambda obj, stream: pickle.dump(obj, stream))
            _atomic_torch_save(good, {"iteration": 100}, target)

            def fail(_obj, stream):
                stream.write(b"incomplete")
                raise OSError("simulated disk failure")

            with self.assertRaises(OSError):
                _atomic_torch_save(SimpleNamespace(save=fail), {"iteration": 200}, target)
            with target.open("rb") as stream:
                self.assertEqual(pickle.load(stream), {"iteration": 100})
            self.assertEqual([file.name for file in Path(tmp).iterdir()], ["latest.pth"])

    def test_resume_refuses_changed_protocol_and_queue(self):
        signature = {"iterations": 30000, "seed": 3}
        order = ["a.png", "b.png"]
        payload = {"format_version": CHECKPOINT_VERSION, "signature": signature,
                   "camera_order": order, "remaining_camera_indices": [1, 0]}
        _assert_resume_compatible(payload, signature, order)
        with self.assertRaisesRegex(ValueError, "unchanged"):
            _assert_resume_compatible(payload, {"iterations": 200, "seed": 3}, order)
        with self.assertRaisesRegex(ValueError, "order"):
            _assert_resume_compatible(payload, signature, order[::-1])
        payload["remaining_camera_indices"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "sampling"):
            _assert_resume_compatible(payload, signature, order)

    def test_train_only_dataset_checks_dimensions_and_extra_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "images").mkdir()
            Image.new("RGB", (8, 6)).save(path / "images/train.png")
            model = ColmapModel(
                {1: ColmapCamera(1, 8, 6, np.array([[5., 0, 3.2], [0, 5., 2.7], [0, 0, 1.]]))},
                {1: ColmapImage(1, 1, "train.png", np.eye(4))},
                {1: ColmapPoint(1, np.array([0., 0., 3.]), np.array([0, 0, 0]))},
            )
            write_colmap_text(path / "sparse/0", model)
            manifest = {"schema_version": 1, "split": "train", "diagnostic": True,
                        "frames": [{"name": "train.png", "sha256": sha256(path / "images/train.png")}]}
            (path / "manifest.json").write_text(json.dumps(manifest))
            _, fingerprint = validate_training_dataset(path)
            self.assertEqual(len(fingerprint), 64)
            (path / "sparse/0/points3D.ply").write_bytes(b"derived cache")
            _, after_cache = validate_training_dataset(path)
            self.assertEqual(fingerprint, after_cache)
            Image.new("RGB", (8, 6)).save(path / "images/test.png")
            with self.assertRaisesRegex(ValueError, "extra"):
                validate_training_dataset(path)
            (path / "images/test.png").unlink()
            # Failed registrations remain attempted train inputs, but are never
            # loaded by native Scene unless they have an exported camera.
            Image.new("RGB", (8, 6)).save(path / "images/unregistered.png")
            manifest["frames"].append({"name": "unregistered.png", "sha256": sha256(path / "images/unregistered.png")})
            (path / "manifest.json").write_text(json.dumps(manifest))
            registered, _ = validate_training_dataset(path)
            self.assertEqual(len(registered.images), 1)
            manifest["test_names"] = ["train.png"]
            (path / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "held-out"):
                validate_training_dataset(path)

    def test_restored_parameters_are_leaf_optimizer_inputs(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        captured = [3] + [torch.nn.Parameter(torch.randn(2, 3)) for _ in range(6)]
        captured += [torch.zeros(2), torch.zeros(2, 1), torch.zeros(2, 1), {}, 1.0]
        restored = _restore_gaussian_parameters(torch, captured, device="cpu")
        self.assertTrue(all(isinstance(restored[i], torch.nn.Parameter) and restored[i].is_leaf for i in range(1, 7)))
        optimizer = torch.optim.Adam(list(restored[1:7]))
        sum(parameter.square().sum() for parameter in restored[1:7]).backward()
        optimizer.step()

    def test_runtime_camera_adapter_preserves_full_projection(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        camera = SimpleNamespace(image_width=640, image_height=480, znear=.01, zfar=100.,
                                 world_view_transform=torch.eye(4, dtype=torch.float64))
        k = np.array([[615., 0, 276.3], [0, 590., 187.4], [0, 0, 1.]])
        set_camera_intrinsics(camera, k, torch)
        point = torch.tensor([.2, -.4, 2., 1.], dtype=torch.float64)
        clip = point @ camera.full_proj_transform
        array_xy = ((clip[:2] / clip[3] + 1) * torch.tensor([640, 480]) - 1) / 2
        expected = k @ np.array([.2, -.4, 2.])
        np.testing.assert_allclose(array_xy.numpy(), expected[:2] / expected[2] - .5)
        self.assertAlmostEqual(camera.FoVx, 2 * np.arctan(640 / (2 * 615.)))

    def test_smoke_cli_has_explicit_diagnostic_marker(self):
        args = make_parser().parse_args(["--dataset", "data", "--output", "run", "--iterations", "200", "--diagnostic"])
        self.assertTrue(args.diagnostic)
        self.assertEqual(args.iterations, 200)
        self.assertFalse(args.resume)


if __name__ == "__main__":
    unittest.main()
