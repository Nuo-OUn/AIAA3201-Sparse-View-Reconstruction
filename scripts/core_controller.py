"""Run only a verified, bounded core graph; no perpetual agent-side polling."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from p4.part3 import check_files, digest
from scripts import controller
from scripts.build_core_continuation import BOOTSTRAP, CONTROL, inside, verify_plan

PRIMARY = Path("/hpc2hdd/home/hyan904/project/Project_4")
ORIGINAL_RECOVERY_GUARD = controller.paused_continuation_ready


def argument(stage, flag, default=None):
    command = stage["command"]
    return command[command.index(flag) + 1] if flag in command else default


def recovery_ready(stage, attempts, root=ROOT):
    """Only a clean, published safe boundary can enable an automatic retry.

    The actual trainer also verifies optimizer, RNG, camera queues, inputs and
    checkpoint protocol on load. This CPU gate does not deserialize torch data.
    """
    if not attempts or not stage.get("recovery_guard"):
        return True
    if attempts[-1].get("status") != "COMPLETED":
        return False
    try:
        folder = inside(root, argument(stage, "--output"))
        cfg = load_json(inside(root, argument(stage, "--config")))
        inputs = load_json(folder / "inputs.json")
        if inputs.get("config_hash") != digest(cfg):
            return False
        action = stage["recovery_guard"]
        if action == "gs":
            status = load_json(folder / "training_status.json")
            protocol = load_json(folder / "training_protocol.json")
            checkpoint = folder / "checkpoints/latest.pth"
            target = cfg["r0_iterations"] + int(argument(stage, "--round", 0)) * cfg["round_iterations"]
            return (status.get("status") == "paused_at_safe_boundary"
                    and type(status.get("iteration")) is int and 0 < status["iteration"] < target
                    and status.get("target_iterations") == target
                    and status.get("protocol_hash") == protocol.get("protocol_hash")
                    and bool(status.get("protocol_hash"))
                    and status.get("dataset_fingerprint") == inputs.get("dataset_fingerprint")
                    and bool(status.get("dataset_fingerprint"))
                    and checkpoint.is_file() and checkpoint.stat().st_size > 0
                    and status.get("checkpoint_sha256") == sha256(checkpoint))
        if action not in ("render", "generate"):
            return False
        status = load_json(folder / ("render_status.json" if action == "render" else "generation_status.json"))
        if (status.get("status") != "paused_at_safe_boundary" or type(status.get("views")) is not int
                or type(status.get("expected")) is not int or not 0 < status["views"] < status["expected"]):
            return False
        rows = list(folder.glob("q*/" + ("render.json" if action == "render" else "generated.json")))
        if len(rows) != status["views"]:
            return False
        for path in rows:
            receipt = load_json(path)
            if not receipt.get("files") or receipt.get("view", {}).get("id") != path.parent.name:
                return False
            check_files(folder, receipt["files"])
        return True
    except (ValueError, OSError, KeyError, TypeError, IndexError):
        return False


def guarded_plan(plan, ledger, root=ROOT):
    result, reasons = deepcopy(plan), {}
    for stage in result["stages"]:
        if all(controller.artifact_ready(spec) for spec in stage["outputs"]):
            continue
        attempts = [row for row in ledger["jobs"] if row["stage"] == stage["name"]]
        if any(row["status"] not in controller.TERMINAL for row in attempts):
            continue
        if stage.get("allocation_status") == "BLOCKED_RUNTIME_ALLOCATION":
            reasons[stage["name"]] = "BLOCKED_RUNTIME_ALLOCATION"
        elif not recovery_ready(stage, attempts, root):
            reasons[stage["name"]] = "FAILED_RECOVERY_REQUIRES_INSPECTION"
            stage["requires"].append({"path": CONTROL, "field": "status", "value": "recovery_blocked"})
    return result, reasons


def forecast(stage, ledger):
    observed = [row["elapsed_seconds"] for row in ledger["jobs"]
                if row["stage"] == stage["name"] and row["status"] == "COMPLETED" and row.get("elapsed_seconds", 0) > 0]
    measured = stage.get("runtime_estimate")
    minutes = [value / 60 for value in measured["estimated_seconds"]] if measured else [1, 20]
    return {"basis": measured["basis"] if measured else "Unmeasured planning interval; not a runtime guarantee.",
            "stage_compute_minutes": minutes, "historical_same_stage_seconds": observed,
            "queue_wait": "Unknown; dependency and each allocation queue are additional.",
            "evaluation_groups": "Separate native validation/test and round evaluations in the core DAG.",
            "export_summary_minutes": [1, 3],
            "total_to_validated_results": "Unknown until native smoke and complete-scene throughput are measured."}


def install_recovery_guard():
    # tick reconciles accounting immediately before checking recovery. Checking
    # only an earlier ledger snapshot would race an active job's completion.
    controller.paused_continuation_ready = lambda stage, attempts: (
        ORIGINAL_RECOVERY_GUARD(stage, attempts) and recovery_ready(stage, attempts))


def execution_guard(plan, root=ROOT):
    if os.name != "posix" or root.resolve() != PRIMARY.resolve():
        raise ValueError("Core execution is restricted to the primary HPC workspace")
    verify_plan(plan, root)
    from scripts.submit_job import current_jobs
    conflicts = [row for row in current_jobs() if str(row["job_id"]) != os.environ.get("SLURM_JOB_ID")
                 and row["job_name"].startswith(("p4_controller", "p4_prepared_controller", "p4_core_controller"))]
    if conflicts:
        raise ValueError("Another project controller is active; refusing duplicate execution")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--plan", default=BOOTSTRAP)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--max-hours", type=float, default=2)
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error("--execute is required; the builder alone never submits")
    if not 0 < args.max_hours <= 23.5:
        parser.error("Controller lifetime must be positive and bounded to 23.5 hours")
    plan = load_json(inside(ROOT, args.plan))
    execution_guard(plan)
    controller.stage_forecast = forecast
    install_recovery_guard()
    stop = time.monotonic() + args.max_hours * 3600
    output = ROOT / "logs" / (Path(args.plan).stem + "_controller_status.json")
    previous = None
    while True:
        try:
            verify_plan(plan)
            ledger = load_json(ROOT / "logs/budget_ledger.json")
            guarded, reasons = guarded_plan(plan, ledger)
            state = controller.tick(guarded, args.plan)
            for name, reason in reasons.items():
                if state["stages"].get(name) not in ("ACTIVE", "COMPLETE"):
                    state["stages"][name] = reason
            state["recovery_or_allocation_blocks"] = reasons
        except Exception as exc:
            state = {"status": "CORE_CONTROLLER_BLOCKED", "error": str(exc)}
        atomic_json(output, state)
        identity = json.dumps(state.get("stages", state), sort_keys=True)
        if identity != previous:
            print(json.dumps(state, ensure_ascii=False), flush=True)
            previous = identity
        outcomes = state.get("stages", {})
        if outcomes and all(value == "COMPLETE" for value in outcomes.values()):
            return
        if (args.once or time.monotonic() >= stop or state["status"] in
                ("CORE_CONTROLLER_BLOCKED", "BLOCKED_NO_RUNNABLE_STAGES", "BLOCKED_ACCOUNTING")):
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
