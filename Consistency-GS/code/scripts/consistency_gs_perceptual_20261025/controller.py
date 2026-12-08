"""Four A800 training branches, followed by one serial A40 evaluation lane.

The controller is a small CPU process. It never imports torch or loads a model.
Commands are argument lists, not shell strings. A bounded allocation runs the
same module with --run-stage; that wrapper binds the scientific receipt to the
Slurm job and immutable protocol. Exit 75 only resumes a verified full-state
checkpoint. Failed work stays in the ledger and is never blindly retried.

Manifest paths are relative to the run directory, except command/code paths.
See test_controller.py for executable examples of the scheduling contracts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "runs/consistency_gs_perceptual_20261025"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
            "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
            "NOT_SUBMITTED"}
QUOTA = {"USER_SUBMIT_LIMIT", "DEBUG_GPU_LIMIT", "DEBUG_CPU_LIMIT",
         "DEBUG_SUBMIT_LIMIT", "DEBUG_CPU_UNAVAILABLE", "DEBUG_A40_UNAVAILABLE"}
STOPPED = {"COMPLETE", "FAILED", "BLOCKED_DEPENDENCY", "BLOCKED_GATE",
           "BLOCKED_BUDGET", "ATTEMPT_LIMIT"}
BJT = timezone(timedelta(hours=8))


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    """Atomic replacement avoids a controller observing half a JSON receipt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.partial")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def inside(run, name):
    path = (run / name).resolve()
    if not path.is_relative_to(run.resolve()):
        raise ValueError("Run-relative path escapes namespace: " + str(name))
    return path


def value_at(data, dotted):
    for part in dotted.split("."):
        data = data[part]
    return data


def validate_manifest(manifest):
    cap = manifest.get("cap_gpu_seconds", 36000)
    if not isinstance(cap, int) or not 0 < cap <= 259200 or manifest.get("lanes") != 4:
        raise ValueError("TeachGS requires an explicit budget at most 72 GPU hours and four emergency A800 lanes")
    manifest.setdefault("cap_gpu_seconds", cap)
    if not manifest.get("protocol_path") or not manifest.get("code_freeze"):
        raise ValueError("Protocol and source freeze are required")
    stages = manifest["stages"]
    names = [stage["name"] for stage in stages]
    if len(set(names)) != len(names) or not names:
        raise ValueError("Duplicate or empty DAG")
    seen = set()
    for stage in stages:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,34}", stage["name"]):
            raise ValueError("Stage name cannot fit the bounded Slurm job name")
        if not isinstance(stage.get("gpu"), bool):
            raise ValueError("Every stage must explicitly declare GPU or CPU")
        if not set(stage.get("requires", [])).issubset(seen):
            raise ValueError("Stages must be a topologically ordered DAG")
        seen.add(stage["name"])
        command = stage["command"]
        if not isinstance(command, list) or not command or not all(isinstance(x, str) and "\0" not in x for x in command):
            raise ValueError("Command must be a nonempty argument list")
        wall = stage["wall_seconds"]
        if not isinstance(wall, int) or not 60 <= wall <= 7200 or wall % 60:
            raise ValueError("Emergency evaluation allocations must be whole minutes, at most 120")
        if not 0 < stage.get("soft_seconds", min(1200, wall - 120)) < stage.get("hard_seconds", wall - 60) < wall:
            raise ValueError("Require soft < hard < Slurm walltime")
        if stage.get("max_attempts", 1) > 1 and not stage.get("checkpoint_receipt"):
            raise ValueError("Continuation requires an explicit full-state receipt")
        if not 1 <= stage.get("max_attempts", 1) <= 160:
            raise ValueError("Bounded continuation attempts required")
        if not 1 <= stage.get("cpus", 4 if stage["gpu"] else 2) <= 16:
            raise ValueError("Invalid CPU request")
        if not re.fullmatch(r"[1-9][0-9]*[MG]", stage.get("memory", "96G" if stage["gpu"] else "8G")):
            raise ValueError("Invalid memory request")
        if not stage.get("ready") or len(stage.get("estimate_minutes", [])) != 2:
            raise ValueError("Every stage needs a receipt and measured/planned ETA")
        if stage.get("requires_terminal") and stage["gpu"]:
            raise ValueError("Only CPU reporting may run after failed dependencies")
    return manifest


def verify_freeze(root, run, manifest):
    frozen = read(inside(run, manifest["code_freeze"]))
    protocol_hash = digest(inside(run, manifest["protocol_path"]))
    if protocol_hash != frozen["protocol_sha256"]:
        raise RuntimeError("Protocol changed after freeze")
    files = frozen["files"]
    if not files:
        raise RuntimeError("Empty source freeze")
    for relative, expected in files.items():
        if digest(root / relative) != expected:
            raise RuntimeError("Frozen source changed: " + relative)
    return protocol_hash


def gpu_committed(rows):
    """Settled actual seconds plus FULL reservations for every unfinished job."""
    return sum((row.get("elapsed_seconds", row["wall_seconds"])
                if row["status"] in TERMINAL else row["wall_seconds"])
               for row in rows if row.get("gpu"))


def occupies_slot(row):
    """A deliberately held training job reserves budget but occupies no GPU slot.

    In particular, four held branches must not prevent a safe75 calibration
    continuation from submitting the allocation needed to release those branches.
    """
    return bool(row.get('gpu')) and not (
        row.get('held_for_calibration') and not row.get('release_done')
        and row.get('status') in {'SUBMITTED','PENDING'})


def history(rows, stage):
    return [r for r in rows if r["stage"] == stage and r["status"] != "NOT_SUBMITTED"]


def envelope_path(run, stage, attempt):
    return run / "control/receipts" / stage / f"attempt_{attempt:02d}.json"


def check_scientific_receipt(run, stage, start_ns=None):
    path = inside(run, stage["ready"])
    if start_ns is not None and path.stat().st_mtime_ns < start_ns:
        raise RuntimeError("Scientific receipt predates this allocation")
    data = read(path)
    if data.get("status") != stage.get("ready_status", "PASS"):
        raise RuntimeError("Scientific gate did not pass: " + stage["name"])
    for key, expected in stage.get("ready_checks", {}).items():
        if value_at(data, key) != expected:
            raise RuntimeError("Scientific gate failed: " + key)
    return {"path":stage["ready"], "sha256":digest(path), "bytes":path.stat().st_size}


def check_checkpoint_receipt(run, stage, protocol_hash, start_ns=None):
    path = inside(run, stage["checkpoint_receipt"])
    if start_ns is not None and path.stat().st_mtime_ns < start_ns:
        raise RuntimeError("Checkpoint receipt is stale")
    receipt = read(path)
    if receipt.get("status") != "CHECKPOINTED" or receipt.get("complete_state") is not True:
        raise RuntimeError("Exit 75 requires complete-state checkpoint evidence")
    if receipt.get("protocol_sha256") != protocol_hash:
        raise RuntimeError("Checkpoint protocol mismatch")
    if not receipt.get("artifacts") or "progress" not in receipt:
        raise RuntimeError("Checkpoint artifacts and progress are required")
    if not any(row.get("role") == "full_state" for row in receipt["artifacts"]):
        raise RuntimeError("At least one full_state checkpoint is required")
    for artifact in receipt["artifacts"]:
        item = inside(run, artifact["path"])
        if item.stat().st_size != artifact["bytes"] or digest(item) != artifact["sha256"]:
            raise RuntimeError("Checkpoint artifact corrupted: " + artifact["path"])
    return {"path":stage["checkpoint_receipt"], "sha256":digest(path),
            "progress":receipt["progress"], "artifacts":receipt["artifacts"]}


def check_stage_gate(run, stage):
    """A planned negative scientific finding skips its branch without a job.

    Missing or malformed evidence is an implementation/configuration failure;
    an explicit, well-formed negative decision is BLOCKED_GATE instead.
    """
    if not stage.get("gate"):
        return {"status":"PASS", "evidence":None}
    path = inside(run, stage["gate"])
    data = read(path)  # Missing JSON/keys deliberately propagate as failures.
    if not isinstance(data, dict) or "status" not in data:
        raise ValueError("Gate receipt must contain an explicit status")
    failed = []
    for key, expected in stage.get("gate_checks", {}).items():
        actual = value_at(data, key)
        if type(actual) is not type(expected) or actual != expected:
            failed.append(key)
    allowed_status = stage.get("gate_status", "PASS")
    if data["status"] != allowed_status or failed:
        return {"status":"BLOCKED_GATE", "reason":data.get("reason", "Scientific gate rejected this branch"),
                "gate_status":data["status"], "failed_checks":failed, "path":stage["gate"]}
    return {"status":"PASS", "evidence":{"path":stage["gate"], "sha256":digest(path),
            "bytes":path.stat().st_size, "gate_checks":stage.get("gate_checks", {})}}


def validate_envelope(run, stage, row, protocol_hash, wanted):
    envelope = read(envelope_path(run, stage["name"], row["attempt"]))
    if (envelope.get("job_id") != str(row["job_id"])
            or envelope.get("protocol_sha256") != protocol_hash
            or envelope.get("stage") != stage["name"]
            or envelope.get("status") != wanted):
        raise RuntimeError("Stage/job/protocol envelope mismatch")
    source = envelope["scientific_receipt" if wanted == "COMPLETE" else "checkpoint_receipt"]
    if digest(inside(run, source["path"])) != source["sha256"]:
        raise RuntimeError("Verified scientific receipt changed")
    if wanted == "COMPLETE":
        check_scientific_receipt(run, stage)
    else:
        check_checkpoint_receipt(run, stage, protocol_hash)
    return envelope


def stage_states(run, manifest, rows, protocol_hash, permanent_blocks=None):
    """Propagate a failed gate without preventing independent branches/report."""
    states, details = {}, {}
    for stage in manifest["stages"]:
        name = stage["name"]
        if name in (permanent_blocks or {}):
            states[name] = "BLOCKED_BUDGET"
            details[name] = permanent_blocks[name]
            continue
        prior = history(rows, name)
        if prior:
            last = prior[-1]
            if last["status"] not in TERMINAL:
                states[name] = "ACTIVE"
                continue
            try:
                if last["status"] == "COMPLETED" and last.get("exit_code") == "0:0":
                    validate_envelope(run, stage, last, protocol_hash, "COMPLETE")
                    states[name] = "COMPLETE"
                    continue
                if last.get("exit_code") == "75:0" and stage.get("checkpoint_receipt"):
                    validate_envelope(run, stage, last, protocol_hash, "CHECKPOINTED")
                    if len(prior) >= stage.get("max_attempts", 1):
                        states[name] = "ATTEMPT_LIMIT"
                        continue
                else:
                    raise RuntimeError("Job failed; only verified exit 75 may continue")
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                states[name] = "FAILED"
                details[name] = str(error)
                continue
        deps = [states[name] for name in stage.get("requires", [])]
        if stage.get("requires_terminal"):
            ready = all(state in STOPPED for state in deps)
        else:
            ready = all(state == "COMPLETE" for state in deps)
            if any(state in STOPPED - {"COMPLETE"} for state in deps):
                states[name] = "BLOCKED_DEPENDENCY"
                continue
        if ready:
            try:
                gate = check_stage_gate(run, stage)
            except (OSError, ValueError, KeyError, TypeError) as error:
                states[name] = "FAILED"
                details[name] = "Missing or malformed gate/configuration: " + str(error)
                continue
            if gate["status"] != "PASS":
                states[name] = "BLOCKED_GATE"
                details[name] = gate
                continue
        states[name] = "READY" if ready else "WAITING_DEPENDENCY"
    return states, details


def stage_estimate(stage, now=None):
    now = now or datetime.now(BJT)
    compute = stage["estimate_minutes"]
    return {"submitted_beijing":now.isoformat(), "queue_wait":"UNKNOWN",
            "compute_minutes_after_resources":compute,
            "evaluation_minutes":stage.get("evaluation_minutes", [0, 0]),
            "export_minutes":stage.get("export_minutes", [0, 1]),
            "finish_if_immediate_beijing":[(now + timedelta(minutes=m)).isoformat() for m in compute],
            "scope":stage.get("estimate_scope", "this bounded allocation; continuation adds queue/load time"),
            "guaranteed":False}


class Controller:
    def __init__(self, manifest_path, root=ROOT):
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        self.run = self.manifest_path.parent.parent
        self.state = self.run / "control"
        self.manifest = validate_manifest(read(self.manifest_path))
        self.state.mkdir(parents=True, exist_ok=True)
        self.protocol_hash = verify_freeze(self.root, self.run, self.manifest)

    def check_identity(self):
        current = read(self.manifest_path)
        if current != self.manifest:
            raise RuntimeError("DAG changed while running")
        verify_freeze(self.root, self.run, self.manifest)
        identity = {"manifest_sha256":digest(self.manifest_path),
                    "protocol_sha256":self.protocol_hash,
                    "code_freeze_sha256":digest(inside(self.run, self.manifest["code_freeze"]))}
        saved = self.state / "execution_identity.json"
        if saved.exists() and read(saved) != identity:
            raise RuntimeError("Existing controller identity differs; preserve and diagnose")
        if not saved.exists():
            write(saved, identity)
            write(self.state / "execution_manifest.json", self.manifest)

    def live_jobs(self):
        result = subprocess.run(["/opt/slurm/bin/squeue", "--array", "-u", "HPC_USER", "-h", "-o", "%i|%j|%T|%P"],
                                text=True, capture_output=True, check=True, timeout=30)
        return {line.split("|")[0]:line.split("|") for line in result.stdout.splitlines() if line}

    def reconcile(self, rows, live):
        for row in rows:
            if row["status"] in TERMINAL or not row.get("job_id"):
                continue
            job = str(row["job_id"])
            if job in live:
                row["status"] = live[job][2]
                continue
            result = subprocess.run(["/opt/slurm/bin/sacct", "-j", job, "--noheader", "-P",
                                     "--format=JobIDRaw,State,ExitCode,ElapsedRaw"],
                                    text=True, capture_output=True, check=True, timeout=30)
            item = next((line.split("|") for line in result.stdout.splitlines() if line.split("|")[0] == job), None)
            if item:
                row.update(status=item[1].split()[0].rstrip("+"), exit_code=item[2], elapsed_seconds=int(item[3]))

    def live_quota(self):
        result = subprocess.run(["/opt/slurm/bin/sacctmgr", "-n", "-P", "show", "qos", "emergency_gpu",
                                 "format=Name,MaxTRESPU,MaxSubmitPU"], text=True, capture_output=True, check=True, timeout=30)
        fields = next(line.split("|") for line in result.stdout.splitlines() if line.split("|")[0] == "emergency_gpu")
        limits = dict(item.split("=", 1) for item in fields[1].split(",") if "=" in item)
        if int(limits.get("gres/gpu:a800", "0")) < 4 or int(limits.get("cpu", "0")) < 16:
            raise RuntimeError("Live quota cannot support four A800 evaluation lanes")
        return {"gpu_limit":4, "cpu_limit":int(limits["cpu"]), "submit_limit":int(fields[2]), "partition":"emergency_gpu"}

    def forecast_block(self, rows, states):
        """Optional probe forecast covers only unallocated, unfinished stages."""
        path = self.manifest.get("budget_forecast")
        after = self.manifest.get("forecast_required_after")
        if not path or (after and states.get(after) != "COMPLETE"):
            return None
        forecast = read(inside(self.run, path))
        if forecast.get("status") != "PASS":
            return "PROBE_BUDGET_FORECAST_DID_NOT_PASS"
        estimates = forecast["gpu_seconds_by_stage"]
        remaining = 0.0
        for stage in self.manifest["stages"]:
            if not stage["gpu"] or states[stage["name"]] in STOPPED | {"ACTIVE"}:
                continue
            name = stage["name"]
            prior_actual = sum(r.get("elapsed_seconds", 0) for r in history(rows, name) if r["status"] in TERMINAL)
            remaining += max(0, float(estimates[name]) - prior_actual)
        total = gpu_committed(rows) + remaining
        write(self.state / "budget_forecast_latest.json", {"utc":utc(), "committed_gpu_seconds":gpu_committed(rows),
              "unallocated_forecast_gpu_seconds":remaining, "forecast_total_gpu_seconds":total,
              "hard_cap_gpu_seconds":self.manifest["cap_gpu_seconds"], "source":path})
        return "PROBE_FORECAST_EXCEEDS_HARD_CAP" if total > self.manifest["cap_gpu_seconds"] else None

    def submit(self, stage, rows):
        if stage["gpu"] and gpu_committed(rows) + stage["wall_seconds"] > self.manifest["cap_gpu_seconds"]:
            return "BLOCKED_BUDGET"
        attempt = len(history(rows, stage["name"])) + 1
        gate = check_stage_gate(self.run, stage)
        if gate["status"] != "PASS": raise RuntimeError("Scientific gate changed")
        wrapper = [str(self.root/"envs/part1/bin/python"), "-B", "-m",
            "scripts.consistency_gs_perceptual_20261025.controller", "--manifest", str(self.manifest_path),
            "--run-stage", stage["name"], "--attempt", str(attempt)]
        import shlex, uuid
        partition = stage.get("partition", "emergency_gpu" if stage["gpu"] else "debug")
        seconds = stage["wall_seconds"]
        command = ["/opt/slurm/bin/sbatch", "--parsable", "--job-name=p4_pcp_"+stage["name"]+"_"+str(attempt),
            "--partition="+partition, "--qos="+partition, "--ntasks=1", "--cpus-per-task="+str(stage.get("cpus",4)),
            "--mem="+stage.get("memory","128G"), "--time="+f"{seconds//3600:02d}:{seconds//60%60:02d}:00",
            "--chdir="+str(self.root), "--output="+str(self.run/"logs/%x-%j.out"),
            "--error="+str(self.run/"logs/%x-%j.err"), "--comment=p4_perceptual_"+uuid.uuid4().hex]
        if stage["gpu"]: command += ["--gres=gpu:"+stage.get("gpu_type","a800")+":1"]
        if stage.get("early_afterok"):command += ["--hold"]
        command += ["--wrap", "exec "+shlex.join(wrapper)]
        row = {"stage":stage["name"], "attempt":attempt, "gpu":stage["gpu"], "wall_seconds":seconds,
            "status":"SUBMITTING", "utc":utc(), "command":stage["command"], "protocol_sha256":self.protocol_hash,
            "gate_evidence":gate["evidence"], "partition":partition, "gpu_type":stage.get("gpu_type","a800").upper() if stage["gpu"] else None,
            "held_for_calibration":bool(stage.get("early_afterok")), "paid_queue_requested":stage["gpu"] and partition=="emergency_gpu", "billing":"Actual institutional billing; no unverified price assertion",
            "sbatch_command":command}
        rows.append(row);write(self.state/"jobs.json",rows)
        try:
            result=subprocess.run(command,cwd=self.root,text=True,capture_output=True,timeout=60)
            row.update(stdout=result.stdout,stderr=result.stderr)
            job=result.stdout.strip().split(";")[0]
            if result.returncode or not job.isdigit(): raise RuntimeError("Unconfirmed sbatch: "+result.stderr)
        except BaseException as error:
            row.update(status="UNKNOWN_SUBMISSION",submission_exception=repr(error));write(self.state/"jobs.json",rows);raise
        row.update(status="SUBMITTED",job_id=job,estimate=stage_estimate(stage));write(self.state/"jobs.json",rows)
        append(self.state/"submission_estimates.jsonl",{"stage":stage["name"],"job_id":job,**row["estimate"]})
        print(json.dumps({"submitted":job,"stage":stage["name"],"estimate":row["estimate"]}),flush=True)
        return "SUBMITTED"

    def tick(self):
        self.check_identity()
        rows = read(self.state / "jobs.json") if (self.state / "jobs.json").exists() else []
        if any(row["status"] in {"SUBMITTING", "UNKNOWN_SUBMISSION"} for row in rows):
            raise RuntimeError("Unresolved submission retained; no automatic duplicate")
        live = self.live_jobs()
        self.reconcile(rows, live)
        write(self.state / "jobs.json", rows)
        blocks_path = self.state / "blocked_stages.json"
        permanent_blocks = read(blocks_path) if blocks_path.exists() else {}
        states, details = stage_states(self.run, self.manifest, rows, self.protocol_hash, permanent_blocks)
        # Pre-submit all four training identities, but allocate no waiting GPUs.
        # Only verified COMPLETE calibration releases them; safe75 calibration
        # continuation never invalidates their Job IDs.
        for row in rows:
            if not row.get('held_for_calibration') or row.get('release_done') or row['status'] in TERMINAL:continue
            stage=next(s for s in self.manifest['stages'] if s['name']==row['stage'])
            if all(states[n]=='COMPLETE' for n in stage['requires']):
                # Reconcile a release acknowledged by Slurm but interrupted before
                # our JSON commit; never submit a second identity for this branch.
                info=subprocess.run(['/opt/slurm/bin/scontrol','show','job','-o',str(row['job_id'])],check=True,capture_output=True,text=True,timeout=30).stdout
                fields=dict(x.split('=',1) for x in info.split() if '=' in x)
                if fields.get('Reason') not in {'JobHeldUser','JobHeldAdmin'}:
                    assert row.get('release_requested_utc'), 'Training job unexpectedly unheld before authorization'
                    row.update(release_done=True,released_utc=utc(),release_reconciled=True)
                    write(self.state/'jobs.json',rows);continue
                dep='afterok:'+':'.join(str(history(rows,n)[-1]['job_id']) for n in stage['requires'])
                row['release_requested_utc']=utc();write(self.state/'jobs.json',rows)
                subprocess.run(['/opt/slurm/bin/scontrol','update','JobId='+str(row['job_id']),'Dependency='+dep],check=True,capture_output=True,text=True,timeout=30)
                subprocess.run(['/opt/slurm/bin/scontrol','release',str(row['job_id'])],check=True,capture_output=True,text=True,timeout=30)
                row.update(release_done=True,released_utc=utc());write(self.state/'jobs.json',rows)
            elif any(states[n] in STOPPED-{'COMPLETE'} for n in stage['requires']):
                subprocess.run(['/opt/slurm/bin/scancel',str(row['job_id'])],check=True,capture_output=True,text=True,timeout=30)
                row['dependent_cancel_reason']='Calibration failed; never allocate a training GPU without frozen mu'
                write(self.state/'jobs.json',rows)
        quota = self.live_quota()
        forecast_block = self.forecast_block(rows, states)
        new_submissions = 0
        for stage in self.manifest["stages"]:
            name = stage["name"]
            early = stage.get("early_afterok") and states[name]=="WAITING_DEPENDENCY" and all(
                history(rows,n) and history(rows,n)[-1].get('job_id') and states[n] in {'ACTIVE','COMPLETE'} for n in stage['requires'])
            if states[name] != "READY" and not early:
                continue
            active_rows = [row for row in rows if row["status"] not in TERMINAL]
            if len(live) + new_submissions >= quota["submit_limit"]:
                continue
            if stage['gpu']:
                partition=stage.get('partition','emergency_gpu')
                if partition=='debug':
                    if any(r['gpu'] for r in active_rows):continue
                    # Include other account jobs in debug's real eight-submit limit.
                    if sum(v[3]=='debug' for v in live.values())>=8:continue
                else:
                    own_train=sum(r['gpu'] and r['stage'].startswith('train_') for r in active_rows)
                    if stage['name'].startswith('train_') and own_train>=4:continue
                    if not early and sum(occupies_slot(r) for r in active_rows)>=4:continue
            if stage["gpu"] and forecast_block:
                states[name] = "BLOCKED_BUDGET"
                details[name] = forecast_block
                continue
            outcome = self.submit(stage, rows)
            if outcome == "SUBMITTED":
                new_submissions += 1
                states[name] = "ACTIVE"
            elif outcome == "BLOCKED_BUDGET":
                states[name] = "BLOCKED_BUDGET"
                details[name] = "Actual plus full in-flight reservation would exceed cap"
        active = any(row["status"] not in TERMINAL for row in rows)
        if not active:
            # In-flight reservations can become smaller actual charges. Only
            # freeze a budget stop once no outstanding allocation can free budget.
            newly_blocked = {name:details.get(name, "Budget exhausted") for name, state in states.items()
                             if state == "BLOCKED_BUDGET" and name not in permanent_blocks}
            if newly_blocked:
                permanent_blocks.update(newly_blocked)
                write(blocks_path, permanent_blocks)
                states, details = stage_states(self.run, self.manifest, rows, self.protocol_hash, permanent_blocks)
        # A report with requires_terminal becomes ready on the next tick after
        # failure propagation. Do not exit merely because an independent branch failed.
        complete = all(state == "COMPLETE" for state in states.values())
        waiting = any(state in {"READY", "WAITING_DEPENDENCY"} for state in states.values())
        status = "COMPLETE" if complete else "NEEDS_ATTENTION" if not active and not waiting else "RUNNING_OR_QUEUED"
        write(self.state / "status.json", {"status":status, "utc":utc(), "stages":states,
              "completed_stages":sorted(k for k, v in states.items() if v == "COMPLETE"),
              "total_stages":len(states), "details":details,
              "gpu_seconds_actual_or_reserved":gpu_committed(rows),
              "hard_cap_gpu_seconds":self.manifest["cap_gpu_seconds"], "live_quota":quota})
        return status, active


def run_stage(controller, name, attempt):
    controller.check_identity()
    stage = next(s for s in controller.manifest["stages"] if s["name"] == name)
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not job.isdigit():
        raise RuntimeError("Scientific commands require an allocated Slurm job")
    gate = check_stage_gate(controller.run, stage)
    if gate["status"] != "PASS":
        raise RuntimeError("Scientific gate no longer passes at allocation start")
    if stage.get("gate"):
        submitted = next(row for row in read(controller.state / "jobs.json")
                         if row["stage"] == name and row["attempt"] == attempt
                         and row["status"] != "NOT_SUBMITTED")
        if submitted.get("gate_evidence") != gate["evidence"]:
            raise RuntimeError("Scientific gate evidence changed after submission")
    if attempt > 1:
        previous = next(row for row in read(controller.state / "jobs.json")
                        if row["stage"] == name and row["attempt"] == attempt - 1
                        and row["status"] != "NOT_SUBMITTED")
        validate_envelope(controller.run, stage, previous, controller.protocol_hash, "CHECKPOINTED")
    start_ns = time.time_ns()
    record = {"stage":name, "attempt":attempt, "job_id":job,
              "protocol_sha256":controller.protocol_hash, "start_utc":utc(),
              "command":stage["command"], "status":"RUNNING"}
    target = envelope_path(controller.run, name, attempt)
    if target.exists():
        raise RuntimeError("Attempt envelope already exists; never overwrite evidence")
    write(target, record)
    env = dict(os.environ, TEACHGS_STAGE=name, TEACHGS_PROTOCOL_SHA256=controller.protocol_hash,
               TEACHGS_SOFT_SECONDS=str(stage.get("soft_seconds", min(1200, stage["wall_seconds"] - 120))),
               TEACHGS_HARD_SECONDS=str(stage.get("hard_seconds", stage["wall_seconds"] - 60)))
    child = None
    old_handler = None
    try:
        child = subprocess.Popen(stage["command"], cwd=controller.root, env=env, start_new_session=True)
        if hasattr(signal, "SIGUSR1"):
            old_handler = signal.getsignal(signal.SIGUSR1)
            signal.signal(signal.SIGUSR1, lambda sig, frame: child.send_signal(signal.SIGUSR1) if child.poll() is None else None)
        try:
            code = child.wait(timeout=float(env["TEACHGS_HARD_SECONDS"]))
        except subprocess.TimeoutExpired:
            # A hung worker is a failure, not a checkpoint. Its last safe state
            # remains untouched; automatic continuation is deliberately disabled.
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
            raise RuntimeError("Worker exceeded hard limit without verified checkpoint exit")
        record["worker_exit_code"] = code
        if code == 0:
            record["scientific_receipt"] = check_scientific_receipt(controller.run, stage, start_ns)
            record["status"] = "COMPLETE"
        elif code == 75 and stage.get("checkpoint_receipt"):
            record["checkpoint_receipt"] = check_checkpoint_receipt(controller.run, stage, controller.protocol_hash, start_ns)
            record["status"] = "CHECKPOINTED"
        else:
            raise RuntimeError("Scientific command failed with exit " + str(code))
        record.update(end_utc=utc(), wrapper_seconds=(time.time_ns() - start_ns) / 1e9)
        write(target, record)
        return code
    except BaseException as error:
        record.update(status="FAILED", error=repr(error), end_utc=utc())
        write(target, record)
        raise
    finally:
        if old_handler is not None:
            signal.signal(signal.SIGUSR1, old_handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RUN / "planning/stages.json")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate frozen DAG without scheduler access")
    parser.add_argument("--run-stage")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--max-hours", type=float, default=72)
    args = parser.parse_args()
    controller = Controller(args.manifest)
    if args.check:
        controller.check_identity()
        print(json.dumps({"status":"PASS", "stages":len(controller.manifest["stages"]),
                          "protocol_sha256":controller.protocol_hash}))
        return 0
    if args.run_stage:
        return run_stage(controller, args.run_stage, args.attempt)
    import fcntl  # Linux only; pure scheduling contracts also run on local Windows.
    with (controller.state / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(controller.state / "controller_process.json", {"pid":os.getpid(), "host":socket.gethostname(),
              "utc":utc(), "max_hours":args.max_hours})
        deadline = time.monotonic() + args.max_hours * 3600
        query_failures = 0
        while True:
            try:
                status, active = controller.tick()
                query_failures = 0
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                # Retrying a READ-ONLY scheduler query cannot create duplicate
                # jobs. Ambiguous submissions are RuntimeError and never enter
                # this path: their durable SUBMITTING row blocks the next tick.
                query_failures += 1
                event = {"utc":utc(), "error":repr(error), "consecutive_query_failures":query_failures}
                append(controller.state / "scheduler_query_errors.jsonl", event)
                if query_failures >= 3 or args.once:
                    write(controller.state / "controller_failure.json", {"status":"NEEDS_ATTENTION", **event})
                    raise
                time.sleep(30 * query_failures)
                continue
            except BaseException as error:
                event = {"status":"NEEDS_ATTENTION", "error":repr(error), "utc":utc()}
                append(controller.state / "controller_failure_history.jsonl", event)
                write(controller.state / "controller_failure.json", event)
                raise
            if args.once or status in {"COMPLETE", "NEEDS_ATTENTION"} or time.monotonic() >= deadline:
                write(controller.state / "controller_exit.json", {"status":status, "utc":utc(),
                      "reason":"controller_lifetime" if time.monotonic() >= deadline else "terminal_or_once",
                      "active_jobs_preserved":active})
                break
            time.sleep(45)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
