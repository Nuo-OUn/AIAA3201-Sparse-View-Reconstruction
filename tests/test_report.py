"""Final validation and test stay distinct when reporting the stage graph."""
from pathlib import Path
import tempfile
import unittest

from p4.common import atomic_json, sha256
from p4.evaluate import aggregate_metrics
from p4.report import Artifacts, _one_run


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "runs/part1/DL3DV-2/colmap"
        self.config = {"gs_iterations": 30000, "snapshot_iterations": [1000, 30000], "status": "locked"}
        atomic_json(self.run / "init_complete.json", {"status": "complete", "diagnostic": False})
        atomic_json(self.run / "gs/training_status.json", {"status": "complete", "iteration": 30000,
                                                            "diagnostic": False, "training_seconds": 100.})
        atomic_json(self.root / "data/prepared/DL3DV-2/manifest.json", {
            "protocol_hash": "data", "frames": [{"image_name": "v.png", "split": "validation"},
                                                  {"image_name": "t.png", "split": "test"}]})

    def evaluation(self, split, iteration, mse):
        folder = self.run / "gs/evaluation" / split / f"iteration_{iteration}"
        rows = [{"image_name": "v.png" if split == "validation" else "t.png",
                 "mse": mse, "ssim": .8, "lpips_alex": .2}]
        atomic_json(folder / "per_frame.json", rows)
        atomic_json(folder / "summary.json", {
            "status": "complete", "diagnostic": False, "iteration": iteration, "split": split,
            "per_frame_alignment": False, "model_updated": False, "data_protocol_hash": "data",
            "per_frame_sha256": sha256(folder / "per_frame.json"),
            "metrics": aggregate_metrics(rows, [rows[0]["image_name"]]),
            "pose_metrics": {"ate_rmse": .1, "rotation_mean_deg": 1.}, "training_elapsed_seconds": 100.})

    def test_final_validation_is_in_convergence_and_test_is_separate(self):
        self.evaluation("validation", 1000, .1)
        self.evaluation("validation", 30000, .01)
        self.evaluation("test", 30000, .001)
        result = _one_run(Artifacts(self.root), "DL3DV-2", "colmap", self.config, {})
        self.assertEqual([row["iteration"] for row in result["validation_convergence"]], [1000, 30000])
        self.assertAlmostEqual(result["validation_convergence"][-1]["metrics"]["psnr_db"], 20.)
        self.assertAlmostEqual(result["final_metrics"]["psnr_db"], 30.)

    def test_completed_training_tracks_the_final_test_stage(self):
        controller = {"stages": {"eval_dl3dv2_colmap_30000": {"status": "COMPLETE"},
                                  "test_dl3dv2_colmap": {"status": "ACTIVE", "reason": "queued"}}}
        result = _one_run(Artifacts(self.root), "DL3DV-2", "colmap", self.config, controller)
        self.assertEqual(result["scheduler_stage"], "test_dl3dv2_colmap")
        self.assertEqual(result["status"], "ACTIVE")
        self.assertEqual(result["scheduler_detail"]["reason"], "queued")

    def test_final_validation_pose_survives_partial_image_evaluation(self):
        atomic_json(self.run / "gs/evaluation/validation/iteration_30000/pose_metrics.json",
                    {"ate_rmse": .125, "rotation_mean_deg": 2.})
        result = _one_run(Artifacts(self.root), "DL3DV-2", "colmap", self.config, {})
        self.assertEqual(result["pose_metrics"]["ate_rmse"], .125)


if __name__ == "__main__":
    unittest.main()
