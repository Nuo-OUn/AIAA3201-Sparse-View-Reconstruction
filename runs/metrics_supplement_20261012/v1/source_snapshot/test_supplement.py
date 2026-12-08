"""CPU regression checks for new diagnostic membership and evidence reuse."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from evaluate_case import reference_target, render_set, native_shadow, Sim3, sha256


class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.frame = {"image_name": "a.png", "split": "train", "processed_path": "train/images/a.png",
                      "processed_sha256": "filled_by_test", "processed_size": [8, 6]}
        self.reference = {"split": "train", "K_processed": [[4, 0, 3.5], [0, 5, 2.5], [0, 0, 1]],
                          "c2w": np.eye(4).tolist()}
        self.identity = Sim3(1, np.eye(3), np.zeros(3))

    def test_known_pixel_centers(self):
        target = reference_target(self.frame, self.reference, self.identity)
        np.testing.assert_array_equal(target["K_colmap"], [[4, 0, 4], [0, 5, 3], [0, 0, 1]])
        np.testing.assert_array_equal(target["model_w2c"], np.eye(4))

    def test_known_sim3_camera_center(self):
        similarity = Sim3(2, np.eye(3), np.array([2, 0, 0]))
        target = reference_target(self.frame, self.reference, similarity)
        # Reference center zero maps to estimated center -1 on x.
        np.testing.assert_array_equal(np.asarray(target["model_w2c"])[:3, 3], [1, 0, 0])

    def test_reject_heldout(self):
        for key in ("test", "validation"):
            bad = copy.deepcopy(self.frame)
            bad["split"] = key
            with self.assertRaises(ValueError):
                reference_target(bad, self.reference, self.identity)

    def test_reject_distorted_reference(self):
        bad = copy.deepcopy(self.reference)
        bad["distortion_processed"] = [.1, 0, 0, 0, 0]
        with self.assertRaises(ValueError):
            reference_target(self.frame, bad, self.identity)

    def test_resume_validates_pixels_and_preserves_float_metrics(self):
        class Fake:
            calls = 0
            def frame(self, target, rgb):
                self.calls += 1
                return rgb, {"mse": .01, "psnr_db": 20., "ssim": .8123456, "lpips_alex": .1, "psnr_infinite": False}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_path = root / self.frame["processed_path"]
            target_path.parent.mkdir(parents=True)
            Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(target_path)
            self.frame["processed_sha256"] = sha256(target_path)
            target = reference_target(self.frame, self.reference, self.identity)
            evaluator = Fake()
            result = render_set(evaluator, root, [target], root / "out", {}, "registered_estimated_cameras")
            again = render_set(evaluator, root, [target], root / "out", {}, "registered_estimated_cameras")
            self.assertEqual(result, again)
            self.assertEqual(evaluator.calls, 1)
            self.assertEqual(result["metrics"]["ssim"], .8123456)
            (root / "out/renders/a.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                render_set(evaluator, root, [target], root / "out", {}, "registered_estimated_cameras")

    def test_shadow_never_links_evaluation_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "original"
            base.mkdir()
            for name in ("input", "model", "dataset"):
                (base / name).mkdir()
            for name in ("input_manifest.json", "native_complete.json", "part2_complete.json"):
                (base / name).write_text("{}")
            native_shadow(base, root / "new")
            self.assertFalse((base / "evaluation").exists())
            self.assertFalse((root / "new/evaluation").exists())
            self.assertEqual((root / "new/model").resolve(), (base / "model").resolve())


if __name__ == "__main__":
    unittest.main(verbosity=2)
