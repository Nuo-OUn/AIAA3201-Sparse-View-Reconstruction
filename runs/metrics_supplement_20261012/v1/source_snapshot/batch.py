"""Bounded render-only batch. Separate processes keep native backends isolated."""
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
OUT = ROOT / "runs/metrics_supplement_20261012/v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["part1", "part2", "part3"], required=True)
    args = parser.parse_args()
    started = time.monotonic()
    plan = load_json(OUT / "plan.json")
    batch_out = OUT / "batches" / args.part
    batch_out.mkdir(parents=True, exist_ok=True)
    results = []
    for case in [r for r in plan["cases"] if r["part"] == args.part]:
        # Leave 60 seconds to record failure/release resources before the 10 min
        # Slurm limit. No unbounded restarts or hidden paid-queue fallback.
        remaining = 540 - (time.monotonic() - started)
        if remaining < 35:
            raise TimeoutError("Bounded batch exhausted; retained per-frame output supports continuation")
        wrapper = "part2_run.sh" if case["native"] else "run_python.sh"
        cmd = ["bash", "scripts/" + wrapper, "-B", "scripts/metrics_supplement_20261012/evaluate_case.py", "--case", case["id"]]
        log = batch_out / (case["id"] + ".log")
        if log.exists():
            raise FileExistsError("Retain previous attempts; choose a new batch version")
        before = time.monotonic()
        with log.open("w") as stream:
            result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=remaining)
        record = {"id": case["id"], "argv": cmd, "returncode": result.returncode,
                  "elapsed_seconds": time.monotonic() - before, "log_sha256": sha256(log)}
        atomic_json(batch_out / (case["id"] + ".command.json"), record)
        results.append(record)
        if result.returncode:
            atomic_json(batch_out / "failed.json", {"results": results})
            raise RuntimeError("Inspect preserved log: " + str(log))
        if case["needs_validation"]:
            done = load_json(OUT / "cases" / case["id"] / "complete.json")
            source = done["validation"]["source"]
            target = OUT / "cases" / case["id"] / "validation_approved"
            argv = [sys.executable, "-B", "-m", "p4.validation_results", "--source", source, "--output", str(target)]
            result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=45)
            atomic_json(batch_out / (case["id"] + ".publication.json"),
                        {"argv": argv, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
            if result.returncode:
                raise RuntimeError(result.stderr)
        atomic_json(batch_out / "progress.json", {"completed": [r["id"] for r in results]})
    atomic_json(batch_out / "complete.json", {"status": "complete", "results": results,
                "elapsed_seconds": time.monotonic() - started,
                "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
