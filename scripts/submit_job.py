#!/usr/bin/env python3
"""Submit bounded Project 4 Slurm jobs with a fail-closed cost ledger.

Run on HPC, for example:
  python scripts/submit_job.py --stage env_smoke --cpu-only --time 00:20:00 -- bash scripts/setup.sh
  python scripts/submit_job.py --stage colmap_room --paid --time 01:00:00 -- python scripts/run.py

Paid GPU jobs require configs/budget.json containing
  {"enabled": true, "max_total_cny": 10.0}
The cap includes settled actual charges and reservations for unfinished jobs.
Unknown submissions retain their reservation and block the same stage until
manually checked; never retry them by deleting the ledger. No jobs are cancelled.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
SLURM_PROFILE = "/opt/slurm/profile.slurm"
RATE = Decimal("0.58")  # Default: one A40 (0.50) + four CPU cores (4 * 0.02).
TERMINAL = {
    "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
}
UNCERTAIN = {"SUBMITTING", "UNKNOWN_SUBMISSION"}


class Blocked(Exception):
    def __init__(self, reason: str, **details):
        super().__init__(reason)
        self.payload = {"status": "BLOCKED", "reason": reason, **details}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def money(value) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise Blocked("INVALID_BUDGET_VALUE", value=str(value)) from None
    if not result.is_finite() or result < 0:
        raise Blocked("INVALID_BUDGET_VALUE", value=str(value))
    return result


def charge(seconds: int, hourly_rate: Decimal = RATE) -> Decimal:
    return (hourly_rate * Decimal(seconds) / Decimal(3600)).quantize(
        Decimal("0.01"), rounding=ROUND_CEILING
    )


def slurm(args: list[str], timeout: int = 30) -> subprocess.CompletedProcess:
    # shlex.join preserves argument boundaries; payloads are not interpolated.
    profile = shlex.quote(SLURM_PROFILE)
    command = "if [ -r " + profile + " ]; then source " + profile + "; fi; exec " + shlex.join(args)
    return subprocess.run(
        ["bash", "-lc", command], cwd=ROOT, text=True,
        capture_output=True, timeout=timeout, check=False,
    )


def query(args: list[str]) -> str:
    try:
        result = slurm(args)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Blocked("SCHEDULER_QUERY_FAILED", tool=args[0], error=str(exc)) from exc
    if result.returncode:
        raise Blocked("SCHEDULER_QUERY_FAILED", tool=args[0], error=result.stderr.strip())
    return result.stdout


@contextmanager
def ledger_lock(path: Path):
    # GPFS provides POSIX flock; one writer covers reserve -> sbatch -> job ID.
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def read_ledger(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "currency": "CNY", "jobs": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or not isinstance(data.get("jobs"), list):
            raise ValueError("Unsupported ledger schema")
        for record in data["jobs"]:
            if not isinstance(record, dict) or not record.get("stage") or not record.get("status"):
                raise ValueError("Invalid job record")
            money(record["cost_reserved_cny"])
            if record.get("cost_actual_cny") is not None:
                money(record["cost_actual_cny"])
        return data
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise Blocked("LEDGER_INVALID_DO_NOT_OVERWRITE", error=str(exc)) from exc


def save_ledger(path: Path, data: dict) -> None:
    data["updated_at"] = now()
    descriptor, temporary = tempfile.mkstemp(prefix=".budget_ledger.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def current_jobs() -> list[dict]:
    output = query([
        "squeue", "--array", "-u", getpass.getuser(), "-h",
        "-o", "%i|%j|%T|%P",
    ])
    jobs = []
    for line in output.splitlines():
        fields = line.strip().split("|")
        if len(fields) != 4:
            raise Blocked("UNEXPECTED_SQUEUE_OUTPUT")
        jobs.append(dict(zip(("job_id", "job_name", "state", "partition"), fields)))
    return jobs


def validate_afterany(job_id: str, ledger: dict, jobs: list[dict], *, cpu_only: bool = False) -> str:
    """Validate one GPU lane tail while the caller holds the shared ledger lock."""
    if not isinstance(job_id, str) or not re.fullmatch(r"[1-9][0-9]*", job_id):
        raise Blocked("INVALID_AFTERANY_JOB_ID")
    if cpu_only:
        raise Blocked("AFTERANY_GPU_CHILD_REQUIRED")
    matches = [row for row in ledger["jobs"] if str(row.get("job_id")) == job_id]
    current = [row for row in jobs if str(row.get("job_id")) == job_id]
    if len(matches) != 1 or len(current) != 1:
        raise Blocked("AFTERANY_PREDECESSOR_NOT_KNOWN_ACTIVE", job_id=job_id)
    predecessor, snapshot = matches[0], current[0]
    active_states = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED"}
    if (predecessor.get("status") not in active_states | {"SUBMITTED"}
            or snapshot.get("state") not in active_states
            or predecessor.get("cpu_only") is not False
            or predecessor.get("partition") not in {"debug", "i64m1tga40u"}
            or snapshot.get("partition") != predecessor["partition"]
            or not predecessor.get("job_name")
            or snapshot.get("job_name") != predecessor["job_name"]):
        raise Blocked("AFTERANY_PREDECESSOR_NOT_KNOWN_ACTIVE_GPU", job_id=job_id)
    # Even a completed/failed child consumes this tail. Reusing the same tail
    # could fork a lane when another submission's result is ambiguous.
    if any(str(row.get("afterany_job_id")) == job_id for row in ledger["jobs"]):
        raise Blocked("AFTERANY_PREDECESSOR_ALREADY_HAS_CHILD", job_id=job_id)
    return job_id


def storage_preflight() -> dict:
    result = subprocess.run(['/usr/lpp/mmfs/bin/mmlsquota', '-u', getpass.getuser(), 'hpc2ssd'],
                            capture_output=True, text=True, timeout=30, check=False)
    rows = [line.split() for line in result.stdout.splitlines() if line.startswith('hpc2ssd ')]
    if result.returncode or len(rows) != 1 or len(rows[0]) < 7 or not rows[0][3].isdigit():
        raise Blocked('SSD_QUOTA_QUERY_FAILED')
    used_kb, in_doubt_kb = int(rows[0][3]), int(rows[0][6])
    # Stop below the 200 GB free allowance, leaving headroom for checkpoints.
    if (used_kb + in_doubt_kb) * 1024 > 185_000_000_000:
        raise Blocked('SSD_FREE_ALLOWANCE_HEADROOM_EXHAUSTED', used_kb=used_kb, in_doubt_kb=in_doubt_kb)
    return {'used_kb': used_kb, 'in_doubt_kb': in_doubt_kb}


def reconcile(ledger: dict, jobs: list[dict]) -> list[dict]:
    active = {item["job_id"]: item for item in jobs}
    changes = []
    for record in ledger["jobs"]:
        if record["status"] in TERMINAL or record["status"] in UNCERTAIN:
            continue
        job_id = str(record.get("job_id", ""))
        if not re.fullmatch(r"\d+", job_id):
            raise Blocked("LEDGER_JOB_ID_INVALID", stage=record["stage"])
        if job_id in active:
            record["scheduler_state"] = active[job_id]["state"]
            continue
        output = query([
            "sacct", "-X", "-n", "-P", "-j", job_id,
            "--format=JobIDRaw,State,ElapsedRaw,AllocCPUS,AllocTRES",
        ])
        for line in output.splitlines():
            fields = line.strip().split("|")
            if len(fields) < 5 or fields[0] != job_id:
                continue
            state = fields[1].split()[0].rstrip("+")
            if state not in TERMINAL:
                record["scheduler_state"] = state
                continue
            if not fields[2].isdigit():
                raise Blocked("INVALID_ACCOUNTING_ELAPSED", job_id=job_id)
            elapsed = int(fields[2])
            # Resources are fixed on submission; check accounting before settling.
            allocated = dict(item.split("=", 1) for item in fields[4].split(",") if "=" in item)
            expected_cpus = int(record.get("cpus", 4))
            expected_gpus = 0 if record.get("cpu_only") else 1
            if record.get("paid") and elapsed > 0:
                if fields[3] != str(expected_cpus) or allocated.get("gres/gpu", str(expected_gpus)) != str(expected_gpus):
                    raise Blocked("UNEXPECTED_ACCOUNTING_RESOURCES", job_id=job_id)
            actual = charge(elapsed, money(record.get("rate_cny_per_hour", RATE))) if record.get("paid") else Decimal("0.00")
            record.update(status=state, scheduler_state=state, elapsed_seconds=elapsed,
                          cost_actual_cny=str(actual), reconciled_at=now())
            changes.append({"job_id": job_id, "status": state, "cost_actual_cny": str(actual)})
            break
    return changes


def committed_cost(ledger: dict) -> Decimal:
    return sum((money(record.get("cost_actual_cny")
                      if record.get("cost_actual_cny") is not None
                      else record["cost_reserved_cny"])
                for record in ledger["jobs"]), Decimal("0"))


def preflight_debug(cpu_only: bool, cpus: int) -> dict:
    output = query(["sinfo", "-h", "-p", "debug", "-N", "-o", "%N|%T|%G"])
    snapshots = []
    candidates = []
    for line in output.splitlines():
        fields = line.strip().split("|")
        if len(fields) != 3:
            raise Blocked("UNEXPECTED_SINFO_OUTPUT")
        node, state, gres = fields
        snapshots.append({"node": node, "state": state, "gres": gres})
        if not state.lower().startswith(("idle", "mixed")):
            continue
        if any(flag in state.lower() for flag in ("drain", "down", "fail", "maint", "resv")):
            continue
        if cpu_only and gres in ("(null)", "N/A", ""):
            candidates.append(node)
        elif not cpu_only and "gpu:a40:" in gres:
            details = query(["scontrol", "show", "node", node, "-o"])
            tokens = dict(token.split("=", 1) for token in details.split() if "=" in token)
            if any(flag in tokens.get("State", "").upper() for flag in ("DRAIN", "DOWN", "FAIL", "MAINT", "RESERVED")):
                continue
            configured = dict(item.split("=", 1) for item in tokens.get("CfgTRES", "").split(",") if "=" in item)
            allocated = dict(item.split("=", 1) for item in tokens.get("AllocTRES", "").split(",") if "=" in item)
            total = int(configured.get("gres/gpu:a40", "0"))
            used = int(allocated.get("gres/gpu:a40", allocated.get("gres/gpu", "0")))
            if total > used and int(tokens.get("CPUTot", "0")) - int(tokens.get("CPUAlloc", "0")) >= cpus:
                candidates.append(node)
    if not candidates:
        raise Blocked("DEBUG_CPU_UNAVAILABLE" if cpu_only else "DEBUG_A40_UNAVAILABLE",
                      nodes=snapshots, action="Retry only after resources recover; no job submitted.")
    return {"nodes_checked": snapshots, "eligible_nodes": candidates}


def parse_time(value: str) -> int:
    if not re.fullmatch(r"\d{1,3}:\d{2}:\d{2}", value):
        raise argparse.ArgumentTypeError("Use HH:MM:SS")
    hours, minutes, seconds = map(int, value.split(":"))
    if minutes >= 60 or seconds >= 60 or hours * 3600 + minutes * 60 + seconds <= 0:
        raise argparse.ArgumentTypeError("Invalid walltime")
    return hours * 3600 + minutes * 60 + seconds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", help="Unique stage name; Slurm job name is p4_<stage>")
    parser.add_argument("--time", type=parse_time, default=1500, metavar="HH:MM:SS")
    parser.add_argument("--cpu-only", action="store_true", help="No GPU; two CPU cores unless --cpus is set")
    parser.add_argument("--cpus", type=int, help="CPU cores; default GPU=4, CPU-only=2 (range 1..16)")
    parser.add_argument("--paid", action="store_true", help="Use low-price i64m1tga40u (GPU) or i64m512u (CPU-only)")
    parser.add_argument("--mem", default="24G", help="Requested memory, e.g. 24G")
    parser.add_argument("--dry-run", action="store_true", help="Check resources and budget without reserving/submitting")
    parser.add_argument("--reconcile", action="store_true", help="Settle known finished jobs from sacct only")
    parser.add_argument("--queue-wait-minutes", type=int, default=360, help="Latest-start allowance, up to 1440; uses Slurm --deadline")
    parser.add_argument("--afterany", help="Append a GPU job after one active known GPU lane tail; numeric job ID only")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        args.cpus = args.cpus if args.cpus is not None else (2 if args.cpu_only else 4)
        # Slurm rounds fractional minutes upward; reserve the full requested limit.
        args.time = ((args.time + 59) // 60) * 60
        if not args.reconcile:
            if not args.stage or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", args.stage):
                raise Blocked("INVALID_STAGE")
            if args.command[:1] == ["--"]:
                args.command = args.command[1:]
            if not args.command or any("\x00" in item for item in args.command):
                raise Blocked("COMMAND_REQUIRED")
            if not re.fullmatch(r"[1-9][0-9]*[MG]", args.mem):
                raise Blocked("INVALID_MEMORY")
            if not 1 <= args.cpus <= 16:
                raise Blocked("CPU_COUNT_MUST_BE_1_TO_16")
            if not args.paid and args.time > 1800:
                raise Blocked("DEBUG_MAX_WALLTIME_30_MINUTES")
            if args.time > 7 * 86400 or not 1 <= args.queue_wait_minutes <= 1440:
                raise Blocked("INVALID_TIME_LIMIT")
        ledger_path = ROOT / "logs" / "budget_ledger.json"
        with ledger_lock(ledger_path.with_suffix(".lock")):
            ledger = read_ledger(ledger_path)
            jobs = current_jobs()
            changes = reconcile(ledger, jobs)
            if not args.dry_run:
                save_ledger(ledger_path, ledger)
            if args.reconcile:
                print(json.dumps({"status": "RECONCILED", "changes": changes,
                                  "cost_committed_cny": str(committed_cost(ledger))}, ensure_ascii=False))
                return 0
            storage = storage_preflight()
            partition_snapshot = query(['sinfo', '-h', '-p', 'i64m512u' if args.cpu_only and args.paid else
                                        'i64m1tga40u' if args.paid else 'debug', '-N', '-o', '%N|%T|%G'])
            job_name = "p4_" + args.stage
            duplicates = [j for j in jobs if j["job_name"] == job_name]
            unfinished = [r for r in ledger["jobs"] if r["stage"] == args.stage and r["status"] not in TERMINAL]
            if duplicates or unfinished:
                raise Blocked("STAGE_ALREADY_ACTIVE_OR_UNRESOLVED", stage=args.stage,
                              jobs=duplicates, ledger_request_ids=[r["request_id"] for r in unfinished])
            if args.afterany is not None:
                validate_afterany(args.afterany, ledger, jobs, cpu_only=args.cpu_only)
            # Count all user jobs, including unrelated work and array elements.
            qos = query(["sacctmgr", "-n", "-P", "show", "qos", "debug", "format=MaxSubmitPU"])
            values = [line.strip().split("|")[0] for line in qos.splitlines() if line.strip()]
            if len(values) != 1 or not values[0].isdigit():
                raise Blocked("DEBUG_SUBMIT_LIMIT_UNKNOWN")
            limit = min(8, int(values[0]))
            if len(jobs) >= limit:
                raise Blocked("USER_SUBMIT_LIMIT", active_jobs=len(jobs), limit=limit)
            hourly_rate = ((Decimal("0.00") if args.cpu_only else Decimal("0.50"))
                           + Decimal("0.02") * args.cpus) if args.paid else Decimal("0.00")
            reservation = charge(args.time, hourly_rate) if args.paid else Decimal("0.00")
            if args.paid:
                try:
                    budget = json.loads((ROOT / "configs" / "budget.json").read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise Blocked("PAID_BUDGET_CONFIG_REQUIRED", error=str(exc)) from exc
                if not isinstance(budget, dict) or budget.get("enabled") is not True:
                    raise Blocked("PAID_DISABLED")
                cap = money(budget.get("max_total_cny"))
                committed = committed_cost(ledger)
                if committed + reservation > cap:
                    raise Blocked("BUDGET_EXCEEDED", cap_cny=str(cap), committed_cny=str(committed),
                                  requested_reservation_cny=str(reservation))
                resources = {"partition": "i64m512u" if args.cpu_only else "i64m1tga40u",
                             "gpu": None if args.cpu_only else "a40:1", "cpus": args.cpus}
            else:
                resources = {"partition": "debug", "gpu": None if args.cpu_only else "a40:1",
                             "cpus": args.cpus, **preflight_debug(args.cpu_only, args.cpus)}
            request_id = uuid.uuid4().hex
            deadline = datetime.now(timezone.utc) + timedelta(seconds=args.time + 5, minutes=args.queue_wait_minutes)
            # sbatch parses this timestamp with TZ=UTC below, independent of host TZ.
            walltime = f"{args.time // 3600:02d}:{args.time % 3600 // 60:02d}:{args.time % 60:02d}"
            sbatch = ["sbatch", "--parsable", "--job-name=" + job_name,
                      "--partition=" + resources["partition"], "--qos=" + resources["partition"],
                      "--ntasks=1", "--cpus-per-task=" + str(resources["cpus"]),
                      "--mem=" + args.mem, "--time=" + walltime,
                      "--deadline=" + deadline.strftime("%Y-%m-%dT%H:%M:%S"),
                      "--chdir=" + str(ROOT), "--output=" + str(ROOT / "logs" / "%x-%j.out"),
                      "--error=" + str(ROOT / "logs" / "%x-%j.err"),
                      "--comment=project4_request_" + request_id]
            if resources["gpu"]:
                sbatch.append("--gres=gpu:a40:1")
            elif resources.get("eligible_nodes"):
                # Keep CPU jobs off the GPU debug host.
                gpu_nodes = [n["node"] for n in resources["nodes_checked"] if "gpu:" in n["gres"]]
                if gpu_nodes:
                    sbatch.append("--exclude=" + ",".join(gpu_nodes))
            if args.afterany is not None:
                sbatch.append("--dependency=afterany:" + args.afterany)
            sbatch.extend(["--wrap", "exec " + shlex.join(args.command)])
            forecast = {
                "basis": "Conservative bounds; throughput has not been measured.",
                "queue_wait": {"estimate": "unknown", "latest_start_allowance_minutes": args.queue_wait_minutes},
                "stage_runtime": {"stage": args.stage, "walltime_limit_seconds": args.time},
                "evaluation_groups": "Not estimated by this wrapper; report each required group in the stage controller.",
                "export_summary": "Included in this job walltime only if present in its command.",
                "total_to_validated_results": "Unknown until workload throughput and remaining evaluation stages are known.",
            }
            if args.afterany is not None:
                forecast["dependency"] = {
                    "type": "afterany", "job_id": args.afterany,
                    "purpose": "GPU lane capacity only; experiment inputs must already be ready.",
                    "queue_deadline": "Absolute from submission; dependency waiting does not extend it.",
                }
            output = {"status": "DRY_RUN" if args.dry_run else "SUBMITTED", "stage": args.stage,
                      "job_id": None, "job_name": job_name, "request_id": request_id,
                      "cost_reserved_cny": str(reservation), "rate_cny_per_hour": str(hourly_rate),
                      "resources": resources, "storage": storage, "partition_snapshot": partition_snapshot,
                      "command": args.command, "sbatch_command": sbatch,
                      "forecast": forecast, "reconciled": changes}
            if args.afterany is not None:
                output["afterany_job_id"] = args.afterany
            if args.dry_run:
                print(json.dumps(output, ensure_ascii=False))
                return 0
            record = {"request_id": request_id, "stage": args.stage, "job_name": job_name,
                      "status": "SUBMITTING", "job_id": None, "paid": args.paid,
                      "cost_reserved_cny": str(reservation), "cost_actual_cny": None,
                      "created_at": now(), "walltime_seconds": args.time, "command": args.command,
                      "partition": resources["partition"], "cpus": args.cpus,
                      "cpu_only": args.cpu_only, "rate_cny_per_hour": str(hourly_rate)}
            if args.afterany is not None:
                record["afterany_job_id"] = args.afterany
            ledger["jobs"].append(record)
            save_ledger(ledger_path, ledger)  # Durable before the possibly ambiguous network call.
            try:
                result = slurm(["env", "TZ=UTC", *sbatch], timeout=60)
                match = re.fullmatch(r"(\d+)(?:;[A-Za-z0-9_.-]+)?", result.stdout.strip())
                if not match:
                    raise RuntimeError("sbatch returned no unambiguous job ID; rc=" + str(result.returncode)
                                       + "; stderr=" + result.stderr.strip())
                record.update(status="SUBMITTED", job_id=match.group(1), submitted_at=now())
                output["job_id"] = match.group(1)
                if result.stderr.strip():
                    output["scheduler_message"] = result.stderr.strip()
            except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
                record.update(status="UNKNOWN_SUBMISSION", last_error=str(exc), updated_at=now())
                output.update(status="UNKNOWN_SUBMISSION", reason=str(exc),
                              action="Do not resubmit. Inspect squeue/sacct and project4_request_" + request_id
                                     + " before manually resolving the ledger entry.")
            save_ledger(ledger_path, ledger)
            print(json.dumps(output, ensure_ascii=False))
            return 0 if record["status"] == "SUBMITTED" else 4
    except Blocked as exc:
        print(json.dumps(exc.payload, ensure_ascii=False))
        return 3
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "BLOCKED", "reason": "LOCAL_OR_SCHEDULER_ERROR", "error": str(exc)}, ensure_ascii=False))
        return 3


if __name__ == "__main__":
    sys.exit(main())
