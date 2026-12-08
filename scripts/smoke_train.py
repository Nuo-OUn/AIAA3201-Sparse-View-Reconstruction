"""Verify a real GPU checkpoint/restart within one 200-iteration smoke job.

This wrapper does not submit jobs. Run it inside one allocated GPU job. It
starts the native adapter with a one-second process budget, verifies the safe
checkpoint, then resumes to the unchanged total budget of 200 iterations.
The completed receipt verifies finite model/Adam state and the exact Python
RNG/camera queue continuation. It does not claim numerical equivalence to an
additional uninterrupted GPU run or validate post-500-step densification.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p4.common import atomic_json, load_json, sha256

ITERATIONS = 200


def assert_finite_state(torch, value, path="checkpoint"):
    """Check nested tensor/numeric state without moving any tensor to a GPU."""
    count = 0
    if torch.is_tensor(value):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise ValueError(f"Nonfinite tensor in {path}")
        return 1
    if isinstance(value, dict):
        for key, child in value.items():
            count += assert_finite_state(torch, child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            count += assert_finite_state(torch, child, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Nonfinite number in {path}")
    return count


def inspect_checkpoint(path, expected_iteration, seed):
    """Load this job's trusted local checkpoint and validate its continuation data."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1 or payload.get("iteration") != expected_iteration:
        raise ValueError("Checkpoint format or iteration does not match training status")
    signature = payload.get("signature", {})
    if signature.get("iterations") != ITERATIONS or signature.get("seed") != seed or signature.get("diagnostic") is not True:
        raise ValueError("Checkpoint must retain the requested seed, diagnostic label and fixed 200-step budget")
    capture = payload.get("gaussians")
    if not isinstance(capture, (tuple, list)) or len(capture) != 12:
        raise ValueError("Checkpoint is missing complete native Gaussian state")
    count = assert_finite_state(torch, capture, "gaussians")
    if capture[1].ndim != 2 or capture[1].shape[1] != 3 or capture[1].shape[0] < 1:
        raise ValueError("Gaussian position tensor is empty or malformed")
    optimizer = capture[10]
    if not isinstance(optimizer, dict) or not optimizer.get("state") or len(optimizer.get("param_groups", [])) != 6:
        raise ValueError("Checkpoint is missing native Adam moments or parameter groups")
    steps = []
    for state in optimizer["state"].values():
        if not all(name in state for name in ("step", "exp_avg", "exp_avg_sq")):
            raise ValueError("Incomplete Adam state")
        steps.append(float(state["step"]))
    # At <500 iterations density control has not run; the only skipped step is
    # the final native optimizer step at the fixed total budget.
    expected_steps = min(expected_iteration, ITERATIONS - 1)
    if not steps or any(step != expected_steps for step in steps):
        raise ValueError(f"Adam update count differs from the native schedule ({expected_steps})")
    order = payload.get("camera_order", [])
    remaining = payload.get("remaining_camera_indices")
    if not order or len(set(order)) != len(order):
        raise ValueError("Invalid camera order")
    if not isinstance(remaining, list) or len(set(remaining)) != len(remaining):
        raise ValueError("Invalid remaining camera queue")
    if any(not isinstance(index, int) or not 0 <= index < len(order) for index in remaining):
        raise ValueError("Out-of-range camera queue index")
    rng = payload.get("rng", {})
    if set(rng) != {"python", "numpy", "torch", "cuda"} or not rng["cuda"]:
        raise ValueError("One or more training RNG streams were not saved")
    assert_finite_state(torch, payload.get("timing", {}), "timing")
    summary = {"iteration": expected_iteration, "gaussians": int(capture[1].shape[0]),
               "finite_tensors_checked": count, "adam_parameter_groups": len(optimizer["param_groups"]),
               "adam_update_steps": steps, "camera_count": len(order), "checkpoint_sha256": sha256(path)}
    # Retain only lightweight state during the second process; no duplicate
    # checkpoint files or GPU model copies are needed for this test.
    continuation = {"signature": signature, "camera_order": order, "remaining": list(remaining),
                    "python_rng": rng["python"], "jobs_started": payload.get("timing", {}).get("jobs_started")}
    del payload, capture, optimizer
    return summary, continuation


def expected_continuation(first_iteration, state):
    """Simulate only remaining camera draws from the saved Python RNG state."""
    rng = random.Random()
    rng.setstate(state["python_rng"])
    remaining = list(state["remaining"])
    for _ in range(first_iteration + 1, ITERATIONS + 1):
        if not remaining:
            remaining.extend(range(len(state["camera_order"])))
        remaining.pop(rng.randint(0, len(remaining) - 1))
    return remaining, rng.getstate()


def run(args):
    """Perform both subprocesses, checking restart evidence before publishing success."""
    started = time.perf_counter()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Smoke continuation verification requires a fresh output directory")
    base = [sys.executable, "-m", "p4.train", "--dataset", str(dataset), "--output", str(output),
            "--iterations", str(ITERATIONS), "--seed", str(args.seed),
            "--checkpoint-iterations", str(ITERATIONS), "--diagnostic"]
    checkpoint = output / "checkpoints/latest.pth"
    try:
        subprocess.run([*base, "--max-seconds", "1"], cwd=ROOT, check=True)
        paused = load_json(output / "training_status.json")
        first_iteration = paused.get("iteration", -1)
        if (paused.get("status") != "paused_at_safe_boundary" or paused.get("reason") != "max_seconds"
                or not 1 <= first_iteration < ITERATIONS or not paused.get("diagnostic")):
            raise ValueError("Initial smoke did not pause before 200; a restart has not been tested")
        first_summary, first_state = inspect_checkpoint(checkpoint, first_iteration, args.seed)
        atomic_json(output / "smoke_pause_verified.json", {"status": "verified", **first_summary})
        expected_queue, expected_rng = expected_continuation(first_iteration, first_state)
        subprocess.run([*base, "--resume"], cwd=ROOT, check=True)
        completed = load_json(output / "training_status.json")
        if (completed.get("status") != "complete" or completed.get("iteration") != ITERATIONS
                or completed.get("target_iterations") != ITERATIONS or not completed.get("diagnostic")):
            raise ValueError("Resumed smoke did not complete the fixed diagnostic budget")
        final_summary, final_state = inspect_checkpoint(checkpoint, ITERATIONS, args.seed)
        if final_state["signature"] != first_state["signature"] or final_state["camera_order"] != first_state["camera_order"]:
            raise ValueError("Training protocol or camera order changed across restart")
        if final_state["remaining"] != expected_queue or final_state["python_rng"] != expected_rng:
            raise ValueError("Resumed camera queue/Python RNG does not match exact continuation")
        if final_state["jobs_started"] != 2 or completed.get("jobs_started") != 2:
            raise ValueError("Checkpoint does not record exactly two trainer processes")
        snapshot = output / "point_cloud/iteration_200"
        metadata = load_json(snapshot / "metadata.json")
        if metadata.get("iteration") != ITERATIONS or metadata.get("ply_sha256") != sha256(snapshot / "point_cloud.ply"):
            raise ValueError("Final native PLY snapshot was not atomically verified")
        receipt = {
            "schema_version": 1, "status": "verified", "diagnostic": True,
            "dataset": str(dataset), "seed": args.seed, "total_iterations": ITERATIONS,
            "trainer_processes": 2, "first_checkpoint": first_summary, "final_checkpoint": final_summary,
            "python_rng_continuation_exact": True, "camera_queue_continuation_exact": True,
            "all_model_optimizer_tensors_finite": True, "native_optimizer_steps": ITERATIONS - 1,
            "dataset_fingerprint": final_state["signature"]["dataset_fingerprint"],
            "final_ply_sha256": metadata["ply_sha256"], "elapsed_seconds": time.perf_counter() - started,
            "scope": "Actual GPU checkpoint restore before density control; no uninterrupted-run numerical comparison",
        }
        atomic_json(output / "smoke_resume_verified.json", receipt)
        print(json.dumps(receipt), flush=True)
        return receipt
    except Exception as error:
        # A training_status='complete' alone must not pass this stronger smoke
        # gate if checkpoint-state verification subsequently finds a problem.
        if output.exists():
            atomic_json(output / "smoke_resume_failed.json", {
                "status": "failed", "type": type(error).__name__, "error": str(error),
                "diagnostic": True, "elapsed_seconds": time.perf_counter() - started,
            })
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
