"""Build the required Part 2/3 graph without submitting any work.

The 574-stage extension graph is deliberately untouched. Official i3dgs cannot
resume, so formal native/evaluation allocations remain blocked until a measured,
source-bound allocation receipt is supplied and the graph is rebuilt.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from p4.part2.pipeline import build_stages as part2_stages
from p4.part3.plan import build_stages as part3_stages

SCENES = ["Waymo-405841", "DL3DV-2", "Re10k-1"]
CONTROL = "configs/core_continuation.json"
PLAN = "configs/core_continuation_pipeline.json"
BOOTSTRAP = "configs/core_continuation_bootstrap.json"
SMOKE_NATIVE = "smoke_p2_native_20261007"


def inside(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Only project-relative artifact paths are allowed")
    return root / path


def seconds(value):
    if not re.fullmatch(r"\d{2}:\d{2}:\d{2}", value):
        raise ValueError("Expected HH:MM:SS allocation limit")
    h, m, s = map(int, value.split(":"))
    if m >= 60 or s >= 60:
        raise ValueError("Invalid allocation limit")
    return h * 3600 + m * 60 + s


def graph_validate(stages):
    names = [stage["name"] for stage in stages]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate core stage names")
    by_name = {stage["name"]: stage for stage in stages}
    for stage in stages:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", stage["name"]):
            raise ValueError("Invalid stage name")
        if not stage.get("outputs") or not stage.get("command"):
            raise ValueError("Stage command and outputs are required")
        if not set(stage.get("depends", [])) <= by_name.keys():
            raise ValueError("Missing dependency")
        for spec in stage["outputs"] + stage.get("requires", []):
            inside(Path("."), spec["path"])
        if stage.get("prefer_debug") and seconds(stage["time"]) > 1500:
            raise ValueError("Core debug allocations are bounded to 25 minutes")
        if stage.get("allow_paid_gpu_fallback"):
            raise ValueError("Automatic paid fallback is forbidden")
        if stage.get("resume_supported") is False and stage["max_attempts"] != 1:
            raise ValueError("Non-resumable i3dgs cannot automatically restart")
    visited, pending = set(), set()
    def visit(name):
        if name in pending:
            raise ValueError("Cycle in core graph")
        if name in visited:
            return
        pending.add(name)
        for predecessor in by_name[name].get("depends", []):
            visit(predecessor)
        pending.remove(name)
        visited.add(name)
    for name in names:
        visit(name)


def read_allocations(path, root=ROOT):
    """Verify evidence; choosing an allocation is a separate reviewable action."""
    receipt = load_json(inside(root, path))
    if receipt.get("status") != "verified" or receipt.get("part2_config_sha256") != sha256(root / "configs/part2.json"):
        raise ValueError("Allocation evidence does not bind the current Part 2 protocol")
    smoke = "runs/diagnostic/part2/DL3DV-2/smoke/gpu_smoke_verified.json"
    if receipt.get("smoke_gate_sha256") != sha256(root / smoke):
        raise ValueError("Allocation evidence requires the successful current GPU smoke gate")
    if not receipt.get("observations"):
        raise ValueError("Measured runtime observations are required")
    for name, expected in receipt["observations"].items():
        if sha256(inside(root, name)) != expected:
            raise ValueError("A measured runtime observation changed")
    result = receipt.get("allocations", {})
    if not result:
        raise ValueError("No measured allocations supplied")
    for name, row in result.items():
        if not re.fullmatch(r"p2_(run|eval)_(waymo405841|dl3dv2|re10k1)_(full|sparse)", name):
            raise ValueError("Allocation is outside the required Part 2 graph")
        bounds = row.get("estimated_seconds")
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
                or not 0 < bounds[0] <= bounds[1] or not row.get("basis")):
            raise ValueError("A positive measured/extrapolated compute interval and basis are required")
        limit = seconds(row["time"])
        if row.get("resource") not in ("debug", "paid") or limit < bounds[1] + 120:
            raise ValueError("Non-resumable allocation needs its full upper estimate plus export margin")
        if row["resource"] == "debug" and limit > 1500:
            raise ValueError("Debug cannot contain this complete native run")
    return result


def build(root=ROOT, allocation_path=None, smoke_native_stage=SMOKE_NATIVE):
    controls = load_json(root / CONTROL)
    if (controls.get("status") != "locked" or controls.get("scenes") != SCENES
            or controls.get("seeds") != [2026] or controls.get("branches") != ["C0", "C1", "C2"]
            or controls.get("paid_compute_cap_cny") != 10):
        raise ValueError("Core scope or existing budget cap changed")
    allocations = read_allocations(allocation_path, root) if allocation_path else {}
    p2_cfg = load_json(root / "configs/part2.json")
    p3_cfg = load_json(root / "configs/part3.json")
    smoke_cfg = load_json(root / "configs/part3_smoke.json")
    p2 = part2_stages(p2_cfg, scenes=SCENES)
    old_smoke = "p2_run_dl3dv2_smoke"
    for stage in p2:
        if stage["name"] == old_smoke:
            stage["name"] = smoke_native_stage
        stage["depends"] = [smoke_native_stage if name == old_smoke else name for name in stage["depends"]]
        stage.update(part="part2", prefer_debug=True, allow_paid_gpu_fallback=False,
                     time="00:15:00" if stage["cpu_only"] else "00:25:00",
                     max_attempts=1, retry_statuses=[])
        if not stage["cpu_only"] and stage.get("formal"):
            row = allocations.get(stage["name"])
            if row is None:
                stage["allocation_status"] = "BLOCKED_RUNTIME_ALLOCATION"
                stage["requires"].append({"path": CONTROL, "field": "part2_formal_allocation",
                                          "value": "unreviewed:" + stage["name"]})
            else:
                stage.update(allocation_status="MEASURED_ALLOCATION", prefer_debug=row["resource"] == "debug",
                             time=row["time"], runtime_estimate=row)
                stage["requires"].append({"path": allocation_path, "field": "status", "value": "verified"})
    p3 = part3_stages(smoke_cfg, config_path="configs/part3_smoke.json")
    p3 += part3_stages(p3_cfg, scenes=SCENES, seeds=[2026], branches=controls["branches"])
    for stage in p3:
        stage.update(part="part3", prefer_debug=True, allow_paid_gpu_fallback=False,
                     time="00:25:00", max_attempts=3, retry_statuses=["COMPLETED"])
        if "--max-seconds" in stage["command"]:
            index = stage["command"].index("--max-seconds") + 1
            stage["command"][index] = "1200"
            stage["recovery_guard"] = stage["action"]
        else:
            stage.update(max_attempts=1, retry_statuses=[])
        if "--dataset" in stage["command"] and stage["name"].endswith("_r0"):
            scene = stage["command"][stage["command"].index("--dataset") + 1].split("/")[2]
            stem = scene.lower().replace("-", "") + "_sparse"
            # A native bridge can exist with too few registered cameras for
            # independent alignment. Do not spend downstream compute until
            # its complete held-out evaluation has validated that bridge.
            stage["depends"].extend(["p2_run_" + stem, "p2_eval_" + stem])
    smoke_evaluations = [stage["name"] for stage in p3
                         if not stage["formal"] and stage["action"] == "independent_evaluation"]
    for stage in p3:
        if stage["formal"] and stage["name"].endswith("_r0"):
            # Every smoke evaluation is needed: C2/R2 alone does not certify
            # C0, R0 evaluation, or either branch's first-round evaluation.
            stage["depends"].extend(smoke_evaluations)
    stages = p2 + p3
    graph_validate(stages)
    paths = [CONTROL, "configs/part1.json", "configs/part2.json", "configs/part3.json", "configs/part3_smoke.json"]
    if allocation_path:
        paths.append(allocation_path)
    for folder in ("p4", "scripts"):
        paths.extend(path.relative_to(root).as_posix() for path in (root / folder).rglob("*")
                     if path.is_file() and path.suffix in (".py", ".sh") and "__pycache__" not in path.parts)
    plan = {"schema_version": 1, "kind": "required_core_continuation", "parts": ["part2", "part3"],
            "protocol_config": CONTROL, "protocol_config_sha256": sha256(root / CONTROL),
            "source_sha256": {name: sha256(root / name) for name in sorted(set(paths))},
            "allocation_evidence": allocation_path, "max_queue_retries": 0, "stages": stages,
            "scope": {"scenes": SCENES, "seeds": [2026], "branches": controls["branches"], "extension_graph_modified": False}}
    bootstrap = {**deepcopy(plan), "parts": ["part2"], "kind": "part2_bootstrap",
                 "stages": [deepcopy(stage) for stage in p2 if stage["name"].endswith("_smoke") or stage["name"] == smoke_native_stage]}
    graph_validate(bootstrap["stages"])
    atomic_json(root / PLAN, plan)
    atomic_json(root / BOOTSTRAP, bootstrap)
    return plan, bootstrap


def verify_plan(plan, root=ROOT):
    graph_validate(plan["stages"])
    if plan.get("kind") not in ("part2_bootstrap", "required_core_continuation"):
        raise ValueError("Not a supported core plan")
    for name, expected in plan["source_sha256"].items():
        if sha256(inside(root, name)) != expected:
            raise ValueError("Source/config changed since core plan preparation: " + name)
    if plan.get("allocation_evidence"):
        read_allocations(plan["allocation_evidence"], root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation-evidence", help="Reviewed measured-runtime allocation receipt; omitted means formal i3dgs is blocked")
    parser.add_argument("--smoke-native-stage", default=SMOKE_NATIVE, help="Must match any already submitted native smoke job; never rename to bypass an uninspected failure")
    args = parser.parse_args()
    plan, bootstrap = build(allocation_path=args.allocation_evidence, smoke_native_stage=args.smoke_native_stage)
    print(json.dumps({"status": "PREPARED_NOT_SUBMITTED", "core_stages": len(plan["stages"]),
                      "bootstrap_stages": len(bootstrap["stages"]), "core_plan": PLAN, "bootstrap_plan": BOOTSTRAP,
                      "blocked_for_runtime_allocation": [stage["name"] for stage in plan["stages"]
                          if stage.get("allocation_status") == "BLOCKED_RUNTIME_ALLOCATION"]}, indent=2))


if __name__ == "__main__":
    main()
