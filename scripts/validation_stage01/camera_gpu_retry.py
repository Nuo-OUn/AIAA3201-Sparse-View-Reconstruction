"""Preserve the first failed validation attempt; retry unchanged camera checks."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

os.environ["GIT_OPTIONAL_LOCKS"] = "0"
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("frozen_camera_validation", HERE / "camera_checks.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
destination = m.VALIDATION / "stage1_camera_gpu_retry"
if destination.exists():
    raise FileExistsError(destination)
probe = m.VALIDATION / "jobs/camera_retry_preflight.json"
vendor = m.ROOT / "vendor/gaussian-splatting"
commands = [
    ["git", "-C", str(vendor), "rev-parse", "HEAD"],
    ["git", "-C", str(vendor), "diff", "--name-only", "HEAD"],
    ["git", "-C", str(vendor), "status", "--porcelain"],
    ["git", "-C", str(vendor), "submodule", "status"],
]
records = []
for command in commands:
    process = subprocess.run(command, text=True, capture_output=True)
    records.append({"command": command, "returncode": process.returncode, "stdout": process.stdout, "stderr": process.stderr})
with probe.open("x", encoding="utf8") as stream:
    json.dump({"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "commands": records,
        "original_script_sha256": m.digest_file(HERE / "camera_checks.py"),
        "wrapper_sha256": m.digest_file(__file__), "prior_job": "12939120",
        "prior_failure": "Pristine vendor guard rejected before any render; retain evidence, do not infer product error",
        "changes": "Only output directory and disable optional Git index locks. Original guard and criteria unchanged."}, stream, indent=2)
m.GPU_OUTPUT = destination
result = m.gpu_checks(SimpleNamespace(output=destination, criteria=m.CPU_OUTPUT / "criteria.json",
                                      vendor=vendor, runs_root=m.ROOT / "runs/part1"))
print(json.dumps({"status": result["status"], "all_passed": result["all_passed"], "cases": len(result["cases"])}))
raise SystemExit(0 if result["all_passed"] else 2)
