"""Bounded Stage 1 orchestration; only invokes validation scripts, never training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/validation_stage01_20261007/jobs"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["cpu", "metrics_gpu", "camera_gpu"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / (args.stage + "_execution.json")
    if dest.exists():
        raise FileExistsError(dest)
    script = "scripts/validation_stage01/"
    commands = {
        "cpu": [[script + "camera_checks.py", "--mode", "cpu"], [script + "metric_checks.py", "--mode", "cpu"]],
        "metrics_gpu": [[script + "metric_checks.py", "--mode", "gpu"], [script + "metric_checks.py", "--mode", "vgg"]],
        "camera_gpu": [[script + "camera_checks.py", "--mode", "gpu"]],
    }[args.stage]
    results = []
    for command in commands:
        started = time.time()
        proc = subprocess.run([sys.executable, "-B", *command], cwd=ROOT, text=True, capture_output=True)
        log = OUT / (args.stage + "_" + Path(command[0]).stem + "_" + command[-1] + ".log")
        with log.open("x", encoding="utf-8") as stream:
            stream.write(proc.stdout + "\nSTDERR\n" + proc.stderr)
        results.append({"command": [sys.executable, "-B", *command], "start_unix": started,
                        "elapsed_seconds": time.time() - started, "returncode": proc.returncode,
                        "log": str(log.relative_to(ROOT))})
    with dest.open("x", encoding="utf-8") as stream:
        json.dump({"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "commands": results}, stream, indent=2)
    print(json.dumps(results))
    return int(any(row["returncode"] for row in results))

if __name__ == "__main__":
    sys.exit(main())
