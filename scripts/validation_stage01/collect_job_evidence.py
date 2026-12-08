"""Single terminal-state Slurm accounting snapshot; no polling or mutation of jobs."""
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/validation_stage01_20261007/jobs"
IDS = ["12939078", "12939111", "12939114", "12939120", "12939127", "12939130", "12939138", "12939156", "12939170"]
TERMINAL = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "DEADLINE"}

def main():
    command = ["/opt/slurm/bin/sacct", "-j", ",".join(IDS), "-n", "-X", "-P", "--format=JobIDRaw,State,ElapsedRaw,AllocCPUS,AllocTRES,Start,End"]
    proc = subprocess.run(command, capture_output=True, text=True, check=True)
    rows = []
    for line in proc.stdout.splitlines():
        fields = line.split("|")
        if not fields or fields[0] not in IDS:
            continue
        job, state, elapsed, cpus, tres, start, end = fields[:7]
        resources = dict(value.split("=", 1) for value in tres.split(",") if "=" in value)
        gpu_count = int(resources.get("gres/gpu", resources.get("gres/gpu:a40", "0")))
        rows.append({"job_id": job, "state": state, "elapsed_seconds": int(elapsed), "cpus": int(cpus),
            "alloc_tres": resources, "gpu_count": gpu_count, "gpu_seconds": gpu_count * int(elapsed),
            "start_beijing": start, "end_beijing": end, "paid_cost_cny": 0})
    if {r["job_id"] for r in rows} != set(IDS) or any(r["state"].split()[0] not in TERMINAL for r in rows):
        raise RuntimeError("Snapshot incomplete or nonterminal: collect only after execution completes")
    OUT.mkdir(parents=True, exist_ok=True)
    total = sum(row["gpu_seconds"] for row in rows)
    result = {"recorded_at": datetime.now(timezone.utc).isoformat(), "command": command, "raw_stdout": proc.stdout,
        "rows": rows, "gpu_budget_seconds": 7200, "gpu_seconds_consumed": total,
        "gpu_hours_consumed": total / 3600, "gpu_seconds_remaining": 7200 - total,
        "cost_cny": 0, "rate_note": "All listed jobs submitted without --paid to debug; includes failed validation attempts"}
    with (OUT / "accounting.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
    for job in IDS:
        for source in (ROOT / "logs").glob("*-" + job + ".*"):
            if source.suffix in [".out", ".err"]:
                with (OUT / source.name).open("xb") as stream:
                    stream.write(source.read_bytes())
    print(json.dumps({k: v for k, v in result.items() if k not in ["rows", "raw_stdout", "command"]}))

if __name__ == "__main__":
    main()
