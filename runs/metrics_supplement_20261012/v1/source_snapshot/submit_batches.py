"""Submit three bounded free-debug evaluation batches and record an honest ETA."""
from pathlib import Path
import datetime as dt
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
OUT = ROOT / "runs/metrics_supplement_20261012/v1"


def main():
    checks = (OUT / "cpu_checks.log").read_text()
    if "Ran 6 tests" not in checks or not checks.rstrip().endswith("OK"):
        raise RuntimeError("CPU regression checks must pass before GPU submission")
    frozen = load_json(ROOT / "runs/stage2_generalization_20261011/planning/stage1_freeze_check.json")
    for row in frozen["scientific_source_checks"]:
        if sha256(ROOT / row["path"]) != row["expected"]:
            raise RuntimeError("Frozen source changed: " + row["path"])
    snapshot = OUT / "source_snapshot"
    snapshot.mkdir(exist_ok=False)
    hashes = {}
    for p in sorted(Path(__file__).parent.glob("*.py")):
        shutil.copy2(p, snapshot / p.name)
        hashes[p.name] = sha256(p)
    atomic_json(OUT / "source_snapshot.json", hashes)
    jobs = []
    for number in (1, 2, 3):
        part = "part" + str(number)
        argv = [sys.executable, "-B", "scripts/submit_job.py", "--stage", "s1_metrics_p%d_20261012" % number,
                "--time", "00:10:00", "--cpus", "4", "--mem", "16G", "--",
                "bash", "scripts/run_python.sh", "-B", "scripts/metrics_supplement_20261012/batch.py", "--part", part]
        call = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=60)
        atomic_json(OUT / ("submission_" + part + ".json"),
                    {"argv": argv, "returncode": call.returncode, "stdout": call.stdout, "stderr": call.stderr})
        if call.returncode:
            raise RuntimeError(call.stdout + call.stderr)
        receipt = json.loads(call.stdout)
        jobs.append({"part": part, "job_id": receipt["job_id"]})
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    estimate = {"submitted_beijing": now.isoformat(), "jobs": jobs, "partition": "debug", "paid_cny": 0,
                "queue_wait": "unknown; user concurrent GPU quota is two; unrelated jobs are retained",
                "render_and_evaluation_gpu_minutes_estimate": [8, 15], "hard_total_gpu_minutes": 30,
                "completion_after_first_allocation_minutes_estimate": [8, 18], "cpu_export_minutes": [1, 3],
                "if_first_allocation_is_immediate_beijing": [(now + dt.timedelta(minutes=m)).strftime("%Y-%m-%d %H:%M") for m in (9, 21)],
                "not_a_scheduler_start_guarantee": True, "training": False, "downloads": False}
    atomic_json(OUT / "submission_forecast.json", estimate)
    print(json.dumps(estimate))


if __name__ == "__main__":
    main()
