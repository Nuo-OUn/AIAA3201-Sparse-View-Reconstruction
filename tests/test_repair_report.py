"""Repair reports distinguish pending evidence, wrong bindings and real deltas."""
from pathlib import Path
import shutil
import tempfile
import unittest

from p4.common import atomic_json, load_json, sha256
from p4.evaluate import aggregate_metrics
from scripts import report_implementation_repair as repair_report


class RepairReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "configs").mkdir()
        original = Path(__file__).resolve().parents[1]
        for name in ("part1.json", "part1_simple_pinhole.json"):
            shutil.copyfile(original / "configs" / name, self.root / "configs" / name)
        self.scene = "Waymo-405841"
        self.config = load_json(self.root / repair_report.CONFIG)
        atomic_json(self.root / f"data/prepared/{self.scene}/manifest.json", {
            "protocol_hash": "shared_split",
            "frames": [{"image_name": "v.png", "split": "validation"},
                       {"image_name": "t.png", "split": "test"}]})

    def build_run(self, variant, mse, include_test=True):
        run = self.root / "runs" / variant / self.scene / "colmap"
        config_hash = (repair_report.CONFIG_SHA256 if variant == "part1_simple_pinhole"
                       else sha256(self.root / "configs/part1.json"))
        frames = [{"name": "train.png", "sha256": "training_rgb"}]
        atomic_json(run / "dataset/manifest.json", {"config_sha256": config_hash,
                    "diagnostic": False, "split": "train", "frames": frames})
        manifest_hash = sha256(run / "dataset/manifest.json")
        atomic_json(run / "init_complete.json", {"status": "complete", "diagnostic": False,
                    "dataset_manifest_sha256": manifest_hash, "input_frames": 1, "registered_frames": 1})
        atomic_json(run / "timing.json", {"status": "complete", "total_wall_seconds": 10.})
        atomic_json(run / "gs/training_status.json", {"status": "complete", "diagnostic": False,
                    "iteration": 30000, "target_iterations": 30000, "training_seconds": 100.})
        atomic_json(run / "gs/training_protocol.json", {"protocol_hash": "training_protocol",
                    "dataset_manifest_sha256": manifest_hash, "frames": frames,
                    "seed": 2026, "iterations": 30000, "diagnostic": False,
                    "dataset_fingerprint": "dataset_fingerprint"})
        atomic_json(run / "gs/run_config.json", {"dataset_fingerprint": "dataset_fingerprint"})
        groups = [("validation", i) for i in self.config["snapshot_iterations"]]
        if include_test:
            groups.append(("test", 30000))
        for split, iteration in groups:
            folder = run / "gs/evaluation" / split / f"iteration_{iteration}"
            rows = [{"image_name": "v.png" if split == "validation" else "t.png",
                     "mse": mse, "ssim": .8, "lpips_alex": .2}]
            atomic_json(folder / "per_frame.json", rows)
            atomic_json(run / f"gs/point_cloud/iteration_{iteration}/metadata.json", {
                        "iteration": iteration, "diagnostic": False,
                        "protocol_hash": "training_protocol", "ply_sha256": "snapshot"})
            atomic_json(folder / "summary.json", {"status": "complete", "diagnostic": False,
                        "iteration": iteration, "split": split,
                        "per_frame_alignment": False, "model_updated": False,
                        "data_protocol_hash": "shared_split",
                        "per_frame_sha256": sha256(folder / "per_frame.json"),
                        "metrics": aggregate_metrics(rows, [rows[0]["image_name"]]),
                        "pose_metrics": {"ate_rmse": .1, "rotation_mean_deg": 1.},
                        "metric_protocol": {"psnr": "same_measured_RGB_MSE"},
                        "inputs": {"training_protocol_hash": "training_protocol", "ply_sha256": "snapshot"}})
        return run

    def test_all_measurements_complete_and_delta_uses_final_test(self):
        self.build_run("part1", .1)
        self.build_run("part1_simple_pinhole", .01)
        summary = repair_report.collect(self.root)
        self.assertTrue(summary["runs"][0]["fully_complete"])
        self.assertEqual(summary["coverage"]["validation_measurements"], 5)
        self.assertEqual(summary["coverage"]["fully_complete"], 1)
        self.assertAlmostEqual(summary["comparisons"][0]["delta_repair_minus_baseline"]["psnr_db"], 10.)
        self.assertFalse(summary["all_configured_runs_complete"])

    def test_validation_never_fills_missing_test_and_report_preserves_baseline(self):
        self.build_run("part1", .1)
        self.build_run("part1_simple_pinhole", .01, include_test=False)
        document = self.root / "docs/PART1_RESULTS.zh-CN.md"
        document.parent.mkdir()
        document.write_text("original baseline")
        repair_report.report(self.root)
        summary = load_json(self.root / "runs/part1_simple_pinhole/summary.json")
        self.assertEqual(summary["runs"][0]["status"], "PENDING")
        self.assertIsNone(summary["runs"][0]["final_metrics"])
        self.assertIsNone(summary["comparisons"][0]["delta_repair_minus_baseline"])
        self.assertEqual(document.read_text(), "original baseline")

    def test_wrong_snapshot_binding_and_corrupt_per_frame_are_rejected(self):
        self.build_run("part1", .1)
        run = self.build_run("part1_simple_pinhole", .01)
        metadata = run / "gs/point_cloud/iteration_30000/metadata.json"
        value = load_json(metadata)
        value["protocol_hash"] = "wrong_run"
        atomic_json(metadata, value)
        summary = repair_report.collect(self.root)
        self.assertEqual(summary["runs"][0]["status"], "INVALID_ARTIFACT")
        self.assertIsNone(summary["runs"][0]["final_metrics"])
        self.assertIsNone(summary["comparisons"][0]["delta_repair_minus_baseline"])
        value["protocol_hash"] = "training_protocol"
        atomic_json(metadata, value)
        per_frame = run / "gs/evaluation/test/iteration_30000/per_frame.json"
        rows = load_json(per_frame)
        rows[0]["mse"] = .5
        atomic_json(per_frame, rows)
        summary = repair_report.collect(self.root)
        self.assertIsNone(summary["runs"][0]["final_metrics"])
        self.assertTrue(any("checksum" in row["error"] for row in summary["artifact_errors"]))

    def test_changed_scientific_config_is_rejected(self):
        path = self.root / repair_report.CONFIG
        value = load_json(path)
        value["seed"] = 17
        atomic_json(path, value)
        with self.assertRaisesRegex(ValueError, "baseline hash"):
            repair_report.collect(self.root)


if __name__ == "__main__":
    unittest.main()
