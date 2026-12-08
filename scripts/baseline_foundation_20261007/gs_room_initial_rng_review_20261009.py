"""Independent CPU review of trusted room initial RNG and first parameter updates.

Reads existing observer snapshots only. Imports neither p4 nor the native trainer
nor their comparison utilities. The numerical post-state tolerance comes from
the already-frozen short-trial criteria; repeat spread is descriptive, not a new
acceptance margin. No CUDA operations, downloads, training or job submission.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/baseline_foundation_20261007/followthrough_20261009"
SOURCE = BASE / "gs_room"
OUTPUT = BASE / "review/gs_room_initial_rng_review_20261009.json"
ROLES = ("native_a", "native_b", "project")
PARAMETERS = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def state_bytes(value, torch, np):
    """Stable type/shape-aware encoding; never invokes a generator or sets RNG."""
    if torch.is_tensor(value):
        if value.device.type != "cpu":
            raise ValueError("State must have been loaded onto CPU")
        arr = value.detach().contiguous().numpy()
        return b"T" + str(value.dtype).encode() + repr(tuple(value.shape)).encode() + arr.tobytes()
    if isinstance(value, np.ndarray):
        return b"A" + value.dtype.str.encode() + repr(value.shape).encode() + value.tobytes(order="C")
    if isinstance(value, (list, tuple)):
        tag = b"L" if isinstance(value, list) else b"U"
        items = [state_bytes(item, torch, np) for item in value]
        return tag + b"".join(len(item).to_bytes(8, "little") + item for item in items)
    if value is None or isinstance(value, (bool, int, float, str)):
        return (type(value).__name__ + ":" + repr(value)).encode("utf-8")
    raise TypeError("Unexpected RNG state type: " + type(value).__name__)


def compare_rng(a, b, torch, np):
    expected = {"python", "numpy", "torch", "cuda"}
    if set(a) != expected or set(b) != expected:
        raise ValueError("Expected complete Python/NumPy/Torch/CUDA state")
    rows = {}
    for stream in sorted(expected):
        x, y = state_bytes(a[stream], torch, np), state_bytes(b[stream], torch, np)
        rows[stream] = {
            "status": "PASS" if x == y else "FAIL",
            "exact_equal": x == y,
            "left_sha256": hashlib.sha256(x).hexdigest(),
            "right_sha256": hashlib.sha256(y).hexdigest(),
            "left_encoded_bytes": len(x), "right_encoded_bytes": len(y),
        }
    return {"status": "PASS" if all(row["exact_equal"] for row in rows.values()) else "FAIL",
            "streams": rows}


def tensor_stats(a, b, torch, atol=None, rtol=None):
    if not torch.is_tensor(a) or not torch.is_tensor(b) or a.shape != b.shape:
        raise ValueError("Matched tensor shapes are required for update comparison")
    x, y = a.detach().double(), b.detach().double()
    if x.device.type != "cpu" or y.device.type != "cpu":
        raise ValueError("Only CPU tensor comparisons are allowed")
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    if not finite:
        return {"finite": False, "shape": list(x.shape), "exact_equal": False,
                "predeclared_tolerance_pass": False if atol is not None else None}
    delta = (x - y).abs()
    result = {"finite": True, "shape": list(x.shape), "exact_equal": bool(torch.equal(x, y)),
              "different_elements": int(torch.count_nonzero(delta)),
              "max_abs": float(delta.max()) if delta.numel() else 0.0,
              "rmse": float(delta.square().mean().sqrt()) if delta.numel() else 0.0}
    if atol is not None:
        # Same reference direction as main compare: |left-right| <= atol+rtol*|right|.
        bound = atol + rtol * y.abs()
        result["predeclared_tolerance_pass"] = bool((delta <= bound).all())
        result["elements_outside_tolerance"] = int(torch.count_nonzero(delta > bound))
    return result


def classify_update(initial, repeat, project_a, project_b, update_a, update_b):
    """Classification, not a causal attribution or a new numerical threshold."""
    values = [initial, repeat, project_a, project_b, update_a, update_b]
    if not all(value["finite"] for value in values):
        return "NONFINITE_STATE_FAIL"
    if not initial["predeclared_tolerance_pass"]:
        return "INITIALIZATION_DIFFERENCE_CONFOUNDS_UPDATE"
    if update_a["exact_equal"] and update_b["exact_equal"]:
        return "EXACT_UPDATE_MATCH_TO_BOTH_NATIVE_RUNS"
    if project_a["predeclared_tolerance_pass"] and project_b["predeclared_tolerance_pass"]:
        return "POST_PARAMETERS_WITHIN_FROZEN_TOLERANCE_UPDATES_NONEXACT"
    if not repeat["predeclared_tolerance_pass"]:
        return "NATIVE_REPEAT_AND_PROJECT_STRICT_POST_MISMATCH_CAUSE_UNVERIFIED"
    return "PROJECT_ONLY_STRICT_POST_MISMATCH_REQUIRES_LOCALIZATION"


def run(source=SOURCE, output=OUTPUT):
    # CPU-only allocation avoids accidentally holding a GPU for this analysis.
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_GPUS"):
        raise RuntimeError("Run this analysis in an existing CPU-only Slurm allocation")
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_relative_to(BASE.resolve()) or not output.is_relative_to((BASE / "review").resolve()):
        raise ValueError("Inputs and independent outputs must remain in the dedicated validation namespace")
    if output.exists():
        raise FileExistsError("Preserve prior independent review output")
    import numpy as np
    import torch
    torch.set_num_threads(max(1, min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))))
    # No cuda.is_available() or generator operations: this remains CPU analysis.
    criteria_path = source / "criteria.json"
    criteria = json.loads(criteria_path.read_text(encoding="utf-8-sig"))
    atol, rtol = criteria["first_tensor_abs"], criteria["first_tensor_rtol"]
    if not (isinstance(atol, (float, int)) and isinstance(rtol, (float, int))
            and math.isfinite(atol) and math.isfinite(rtol) and atol >= 0 and rtol >= 0):
        raise ValueError("Missing or invalid frozen numerical tolerance")
    loaded, provenance = {}, []
    for role in ROLES:
        loaded[role] = {}
        for phase, step in (("initial", 0), ("post", 1)):
            path = source / role / "observer" / f"{phase}_{step:04d}.pth"
            before = sha(path)
            # Only trusted, project-produced observer artifacts in this namespace.
            value = torch.load(path, map_location="cpu", weights_only=False)
            if value.get("phase") != phase or value.get("iteration") != step or len(value["gaussians"]) != 12:
                raise ValueError("Wrong observer phase, iteration or native capture schema: " + str(path))
            after = sha(path)
            if before != after:
                raise ValueError("Snapshot changed during analysis: " + str(path))
            loaded[role][phase] = value
            provenance.append({"path": str(path), "sha256": after, "bytes": path.stat().st_size})
    rng_pairs = {}
    for left, right in (("native_a", "native_b"), ("native_a", "project"), ("native_b", "project")):
        rng_pairs[left + "__" + right] = compare_rng(loaded[left]["initial"]["rng"], loaded[right]["initial"]["rng"], torch, np)
    all_rng_equal = all(pair["status"] == "PASS" for pair in rng_pairs.values())
    parameter_rows = []
    for index, name in enumerate(PARAMETERS, 1):
        start = {role: loaded[role]["initial"]["gaussians"][index] for role in ROLES}
        final = {role: loaded[role]["post"]["gaussians"][index] for role in ROLES}
        # Subtract in float64 so diagnostics measure the stored float32 values'
        # actual update, without introducing an extra float32 cancellation.
        updates = {role: final[role].double() - start[role].double() for role in ROLES}
        pairs = {}
        for left, right in (("native_a", "native_b"), ("native_a", "project"), ("native_b", "project")):
            pairs[left + "__" + right] = {
                "initial": tensor_stats(start[left], start[right], torch, atol, rtol),
                "post": tensor_stats(final[left], final[right], torch, atol, rtol),
                "update_difference": tensor_stats(updates[left], updates[right], torch),
            }
        repeat, pa, pb = (pairs[key] for key in ("native_a__native_b", "native_a__project", "native_b__project"))
        initial_contract = {
            "finite": all(pair["initial"]["finite"] for pair in pairs.values()),
            "predeclared_tolerance_pass": all(pair["initial"]["predeclared_tolerance_pass"] for pair in pairs.values()),
        }
        classification = classify_update(initial_contract, repeat["post"], pa["post"], pb["post"],
                                         pa["update_difference"], pb["update_difference"])
        magnitude = {}
        for role in ROLES:
            finite_update = bool(torch.isfinite(updates[role]).all())
            magnitude[role] = {
                "finite": finite_update,
                "max_abs_update": (float(updates[role].abs().max()) if updates[role].numel() else 0.0) if finite_update else None,
                "update_l2": float(updates[role].square().sum().sqrt()) if finite_update else None,
            }
        parameter_rows.append({"parameter": name, "pairs": pairs, "update_magnitudes": magnitude,
                               "classification": classification,
                               "interpretation": "Native repeat spread is observed once; it is not an acceptance tolerance or proof of a stochastic root cause."})
    result = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_FOUR_INITIAL_RNG_STREAMS" if all_rng_equal else "FAIL_INITIAL_RNG_STREAM_MATCH",
        "scope": "Initial Python/NumPy/Torch/CUDA RNG identity and one completed parameter update only; no convergence or full-baseline PASS.",
        "job_id": os.environ["SLURM_JOB_ID"], "cpu_only": True,
        "implementation": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__)),
                           "torch": str(torch.__version__), "numpy": str(np.__version__), "python": sys.version,
                           "project_or_native_training_modules_imported": False},
        "criteria": {"path": str(criteria_path), "sha256": sha(criteria_path),
                     "post_parameter_atol": atol, "post_parameter_rtol": rtol,
                     "update_difference_tolerance": None,
                     "rule": "Reuse frozen post-parameter tolerance; exact/delta update statistics are descriptive, with no new threshold."},
        "snapshots": provenance, "rng_pairs": rng_pairs, "first_update_parameters": parameter_rows,
        "import_seed_order_interpretation": (
            "All four observed initial streams match. The different seed/import placement caused no observable RNG-state difference before sampling in these three executions."
            if all_rng_equal else
            "A concrete initial RNG-state mismatch exists; seed/import placement is only one candidate until the differing stream is localized."),
        "unverified": ["Any seed other than0", "Any future environment or dependency version", "Full30000-step training equivalence", "Cause of nonexact parameter updates"],
    }
    if any(name == "p4" or name.startswith("p4.") or name in {"gs_validate", "room_independent_native"} for name in sys.modules):
        raise RuntimeError("Independent analysis imported a forbidden project/reference comparison module")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "output": str(output),
                      "update_classifications": {row["parameter"]: row["classification"] for row in parameter_rows}}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    run(options.source, options.output)
