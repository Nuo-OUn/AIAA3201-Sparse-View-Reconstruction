"""Read-only interpretation of frozen replay traces; preserve prior summaries.

Correct a diagnostic aggregation bug: bootstrap_start.is_test is a LIST of
booleans, so a nonempty all-False list must not count as test-frame usage.
"""
from collections import Counter
import json
from pathlib import Path
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/baseline_foundation_20261007"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def run():
    reports = []
    for folder in sorted((BASE / "i3dgs_cases").iterdir()):
        events, summary, manifest = [read(folder / name) for name in ("events.json", "summary.json", "input_manifest.json")]
        flags, unsupported = [], []
        for event in events:
            if "is_test" not in event:
                continue
            value = event["is_test"]
            if isinstance(value, bool):
                flags.append(value)
            elif event["kind"] == "bootstrap_start" and isinstance(value, list) and all(isinstance(v, bool) for v in value):
                flags.extend(value)
            else:
                unsupported.append({"kind": event["kind"], "value": value})
        if unsupported:
            raise ValueError("Unexpected is_test event schema")
        strict = manifest["test_hold"] == -1
        seen = [e["name"] for e in events if e["kind"] == "input_seen"]
        gates = dict(summary["checks"])
        gates["strict_no_test_frames"] = not strict or not any(flags)
        gates["excluded_internal_rgb_never_consumed"] = not (set(manifest["excluded_internal_holdouts"]) & set(seen))
        bootstrap = [e for e in events if e["kind"] == "bootstrap_start"]
        before, after = None, read(folder / "model/metadata.json")
        if folder.name.startswith("re10k"):
            old = ROOT / "runs/part2/Re10k-1" / manifest["source_setting"] / "model/metadata.json"
            before = read(old)
        comparison = None
        if before is not None:
            old_frames = {k["info"]["name"]: k for k in before["keyframes"]}
            new_frames = {k["info"]["name"]: k for k in after["keyframes"]}
            names_equal = set(old_frames) == set(new_frames)
            comparison = {"retained_names_equal": names_equal, "metadata_focal_abs_delta": abs(before["config"]["f"]-after["config"]["f"]),
                          "max_pose_abs_delta": max(float(np.max(np.abs(np.asarray(old_frames[n]["Rt"])-np.asarray(new_frames[n]["Rt"])))) for n in old_frames) if names_equal else None}
        reports.append({"case": folder.name, "status": "PASS" if all(gates.values()) else "FAIL", "corrected_checks": gates,
            "prior_summary_preserved": True, "prior_false_gate_root_cause": "truthiness_of_nonempty_bootstrap_boolean_list" if strict else None,
            "input_seen": len(seen), "retained_keyframes": len(after["keyframes"]),
            "bootstrap_at_eof": bool(bootstrap and bootstrap[-1]["input_seen_so_far"] == len(seen)),
            "bootstrap_frame_names": [e["names"] for e in bootstrap],
            "optimization_loop_count": sum(e["kind"] == "optimization_loop_begin" for e in events),
            "optimization_step_calls": sum(e["kind"] == "optimization_step_begin" for e in events),
            "empty_gaussian_noop_calls": sum(e["kind"] == "optimization_step_begin" and e["gaussians"] == 0 for e in events),
            "actual_gaussian_updates": sum(e["kind"] == "gaussian_step" for e in events),
            "per_frame_gradient_steps": dict(Counter(e["name"] for e in events if e["kind"] == "keyframe_step")),
            "test_photometric_pose_steps": sum(e["kind"] == "keyframe_step" and e["is_test"] for e in events),
            "actual_test_gaussian_steps": sum(e["kind"] == "gaussian_step" and e["is_test"] for e in events),
            "old_to_replay_metadata": comparison,
            "source_sha256": {f:sha(folder/f) for f in ("events.json","summary.json","input_manifest.json","exposure_regression.json")}})
    result = {"script_sha256":sha(__file__), "criterion_sha256":sha(BASE/"i3dgs_criteria.json"), "diagnostic_bug_only":True,
              "scope":"No existing code, criteria, input, model or replay summary modified", "cases":reports}
    with (BASE/"i3dgs_trace_audit.json").open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    run()
