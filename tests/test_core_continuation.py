"""CPU-only fail-closed tests; never call Slurm or initialize a GPU."""
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from p4.common import atomic_json, load_json, sha256
from p4.part3 import digest
from scripts import build_core_continuation as builder
from scripts import core_controller


class CorePlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "configs").mkdir()
        for name in ("core_continuation.json", "part1.json", "part2.json", "part3.json", "part3_smoke.json"):
            shutil.copy2(builder.ROOT / "configs" / name, self.root / "configs" / name)

    def test_required_scope_and_bootstrap_reuse_native_job(self):
        plan, smoke = builder.build(self.root)
        self.assertEqual(len(smoke["stages"]), 3)
        self.assertIn(builder.SMOKE_NATIVE, [s["name"] for s in smoke["stages"]])
        self.assertEqual(plan["scope"]["seeds"], [2026])
        self.assertEqual(plan["scope"]["branches"], ["C0", "C1", "C2"])
        self.assertFalse((self.root / "configs/prepared_pipeline.json").exists())
        formal = [s for s in plan["stages"] if s["part"] == "part2" and s.get("formal")]
        self.assertEqual(len(formal), 12)
        for stage in formal:
            self.assertEqual(stage["allocation_status"], "BLOCKED_RUNTIME_ALLOCATION")
            self.assertEqual(stage["max_attempts"], 1)
            gate = stage["requires"][-1]
            self.assertNotEqual(load_json(self.root / gate["path"])[gate["field"]], gate["value"])
        for stage in plan["stages"]:
            self.assertNotIn("2027", stage["name"])
            self.assertNotIn("room", stage["name"])
            self.assertNotIn("_c3", stage["name"])
            self.assertFalse(stage["allow_paid_gpu_fallback"])
            if stage["part"] == "part3" and "--max-seconds" in stage["command"]:
                self.assertEqual(core_controller.argument(stage, "--max-seconds"), "1200")
                self.assertEqual(stage["time"], "00:25:00")
                self.assertEqual(stage["retry_statuses"], ["COMPLETED"])
        builder.verify_plan(plan, self.root)

    def test_source_change_rejects_plan(self):
        plan, _ = builder.build(self.root)
        cfg = self.root / "configs/part3.json"
        cfg.write_text(cfg.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            builder.verify_plan(plan, self.root)

    def test_sparse_evaluation_and_entire_smoke_gate_every_formal_r0(self):
        plan, _ = builder.build(self.root)
        stages = {stage["name"]: stage for stage in plan["stages"]}
        smoke = {name for name, stage in stages.items() if stage["part"] == "part3" and not stage["formal"]}
        smoke_evaluations = {name for name in smoke if stages[name]["action"] == "independent_evaluation"}
        self.assertEqual(len(smoke), 14)
        self.assertEqual(len(smoke_evaluations), 5)
        def ancestors(name):
            found = set()
            for dependency in stages[name]["depends"]:
                found.add(dependency)
                found.update(ancestors(dependency))
            return found
        r0 = [stage for stage in stages.values() if stage["part"] == "part3" and stage["name"].endswith("_r0")]
        self.assertEqual(len(r0), 4)
        for stage in r0:
            scene = core_controller.argument(stage, "--dataset").split("/")[2]
            expected = "p2_eval_" + scene.lower().replace("-", "") + "_sparse"
            self.assertIn(expected, stage["depends"])
            if stage["formal"]:
                self.assertTrue(smoke_evaluations <= set(stage["depends"]))
                self.assertTrue(smoke <= ancestors(stage["name"]))
            else:
                self.assertFalse(smoke & set(stage["depends"]))
        builder.graph_validate(plan["stages"])

    def test_inspected_new_smoke_identity_is_explicit(self):
        _, smoke = builder.build(self.root, smoke_native_stage="smoke_p2_after_inspected_fix")
        names = [s["name"] for s in smoke["stages"]]
        self.assertIn("smoke_p2_after_inspected_fix", names)
        self.assertEqual(smoke["stages"][-1]["depends"], ["smoke_p2_after_inspected_fix"])

    def test_invalid_debug_limit_and_nonresumable_retry_rejected(self):
        _, smoke = builder.build(self.root)
        bad = deepcopy(smoke["stages"])
        bad[1]["time"] = "01:00:00"
        with self.assertRaises(ValueError):
            builder.graph_validate(bad)
        bad[1]["time"], bad[1]["max_attempts"] = "00:25:00", 2
        with self.assertRaises(ValueError):
            builder.graph_validate(bad)

    def allocation(self):
        gate = self.root / "runs/diagnostic/part2/DL3DV-2/smoke/gpu_smoke_verified.json"
        atomic_json(gate, {"status": "verified"})
        observed = self.root / "logs/native_timing.json"
        atomic_json(observed, {"elapsed_seconds": 100})
        result = {"status": "verified", "part2_config_sha256": sha256(self.root / "configs/part2.json"),
                  "smoke_gate_sha256": sha256(gate), "observations": {"logs/native_timing.json": sha256(observed)},
                  "allocations": {"p2_run_re10k1_sparse": {"estimated_seconds": [100, 200],
                    "basis": "Measured smoke extrapolated by frame and iteration count", "resource": "debug", "time": "00:10:00"}}}
        atomic_json(self.root / "logs/allocations.json", result)
        return result

    def test_only_measured_stages_are_released(self):
        self.allocation()
        plan, _ = builder.build(self.root, allocation_path="logs/allocations.json")
        ready = [s for s in plan["stages"] if s.get("allocation_status") == "MEASURED_ALLOCATION"]
        self.assertEqual([s["name"] for s in ready], ["p2_run_re10k1_sparse"])
        self.assertEqual(ready[0]["time"], "00:10:00")
        self.assertEqual(len([s for s in plan["stages"] if s.get("allocation_status") == "BLOCKED_RUNTIME_ALLOCATION"]), 11)

    def test_reject_short_allocation_and_changed_observation(self):
        allocation = self.allocation()
        allocation["allocations"]["p2_run_re10k1_sparse"]["time"] = "00:03:00"
        atomic_json(self.root / "logs/allocations.json", allocation)
        with self.assertRaisesRegex(ValueError, "upper estimate"):
            builder.read_allocations("logs/allocations.json", self.root)
        self.allocation()
        atomic_json(self.root / "logs/native_timing.json", {"elapsed_seconds": 200})
        with self.assertRaisesRegex(ValueError, "observation changed"):
            builder.read_allocations("logs/allocations.json", self.root)


class CoreRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "run"
        self.cfg = {"r0_iterations": 7000, "round_iterations": 3000}
        atomic_json(self.root / "config.json", self.cfg)
        atomic_json(self.folder / "inputs.json", {"config_hash": digest(self.cfg), "dataset_fingerprint": "data"})
        self.stage = {"command": ["runner", "--output", "run", "--config", "config.json"], "recovery_guard": "gs"}
        self.attempts = [{"status": "COMPLETED"}]

    def train_receipt(self):
        checkpoint = self.folder / "checkpoints/latest.pth"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"saved optimizer and RNG (test fixture)")
        atomic_json(self.folder / "training_protocol.json", {"protocol_hash": "protocol"})
        atomic_json(self.folder / "training_status.json", {"status": "paused_at_safe_boundary", "iteration": 1500,
            "target_iterations": 7000, "protocol_hash": "protocol", "dataset_fingerprint": "data",
            "checkpoint_sha256": sha256(checkpoint)})
        return checkpoint

    def test_clean_training_pause_resumes_but_corrupt_checkpoint_does_not(self):
        checkpoint = self.train_receipt()
        self.assertTrue(core_controller.recovery_ready(self.stage, self.attempts, self.root))
        checkpoint.write_bytes(b"changed")
        self.assertFalse(core_controller.recovery_ready(self.stage, self.attempts, self.root))

    def test_failed_timed_out_and_missing_status_never_restart(self):
        for status in ("FAILED", "TIMEOUT", "PREEMPTED", "NODE_FAIL", "COMPLETED"):
            self.assertFalse(core_controller.recovery_ready(self.stage, [{"status": status}], self.root))
        self.assertTrue(core_controller.recovery_ready(self.stage, [], self.root))

    def test_render_pause_requires_all_published_view_hashes(self):
        self.stage["recovery_guard"] = "render"
        view = self.folder / "q1_0000"
        view.mkdir()
        (view / "render.png").write_bytes(b"pixels")
        atomic_json(view / "render.json", {"view": {"id": "q1_0000"},
                    "files": {"q1_0000/render.png": sha256(view / "render.png")}})
        atomic_json(self.folder / "render_status.json", {"status": "paused_at_safe_boundary", "views": 1, "expected": 8})
        self.assertTrue(core_controller.recovery_ready(self.stage, self.attempts, self.root))
        (view / "render.png").write_bytes(b"changed")
        self.assertFalse(core_controller.recovery_ready(self.stage, self.attempts, self.root))

    def test_recovery_gate_runs_inside_controller_after_reconcile(self):
        original = core_controller.controller.paused_continuation_ready
        self.addCleanup(setattr, core_controller.controller, "paused_continuation_ready", original)
        with patch.object(core_controller, "recovery_ready", return_value=False) as gate:
            core_controller.install_recovery_guard()
            self.assertFalse(core_controller.controller.paused_continuation_ready(self.stage, self.attempts))
            gate.assert_called_once_with(self.stage, self.attempts)


if __name__ == "__main__":
    unittest.main()
