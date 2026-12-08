"""Pure scheduler-environment/submit-ledger cross-check; no Slurm CLI."""
from __future__ import annotations
import json
import hashlib
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
RUNNER = 'scripts/baseline_foundation_20261007/selective_rerun_v3.py'


def validate_allocation(scene, approval_path, environment, ledger, now_epoch):
    required = ('SLURM_JOB_ID', 'SLURM_JOB_NAME', 'SLURM_JOB_PARTITION',
                'SLURM_JOB_START_TIME', 'SLURM_JOB_END_TIME', 'SLURM_CPUS_PER_TASK')
    if any(not environment.get(name) for name in required):
        raise RuntimeError('Missing scheduler-exported allocation identity or epoch bounds')
    job = environment['SLURM_JOB_ID']
    if not job.isdigit() or ledger.get('version') != 1:
        raise RuntimeError('Invalid scheduler job identity or ledger schema')
    rows = [r for r in ledger['jobs'] if str(r.get('job_id')) == job]
    if len(rows) != 1:
        raise RuntimeError('Allocation must match exactly one durable submission ledger entry')
    row = rows[0]
    expected = ['bash', 'scripts/run_python.sh', '-B', RUNNER, '--mode', 'run',
                '--scene', scene, '--approval', str(approval_path)]
    if row.get('command') != expected:
        raise RuntimeError('Submission command/scene/approval differs from this exact recovery allocation')
    if (row.get('job_name') != environment['SLURM_JOB_NAME'] or row.get('partition') != environment['SLURM_JOB_PARTITION']
            or row.get('partition') != 'debug' or row.get('paid') is not False or row.get('cpu_only') is not False
            or row.get('status') not in ('SUBMITTED', 'RUNNING') or not row.get('request_id')):
        raise RuntimeError('Submission identity, free debug GPU policy or state mismatch')
    try:
        start, end = int(environment['SLURM_JOB_START_TIME']), int(environment['SLURM_JOB_END_TIME'])
        cpus = int(environment['SLURM_CPUS_PER_TASK'])
        wall = int(row['walltime_seconds'])
    except (ValueError, TypeError, KeyError) as error:
        raise RuntimeError('Invalid scheduler numeric allocation bounds') from error
    if cpus != int(row['cpus']) or cpus != 4:
        raise RuntimeError('CPU allocation differs from the reviewed four-core job')
    if end - start != wall or not 60 < wall <= 840:
        raise RuntimeError('Scheduler epoch span must equal submitted walltime and be at most 14 minutes')
    if not math.isfinite(now_epoch) or now_epoch < start or now_epoch >= end:
        raise RuntimeError('Current epoch is outside the scheduler allocation')
    remaining = end - now_epoch
    deadline = min(840, math.floor(remaining - 60))
    if deadline < 45:
        raise RuntimeError('Insufficient allocation remaining after the 60-second exit margin')
    return {'source': 'scheduler_exported_epochs_cross_checked_with_durable_submit_ledger',
            'job_id': job, 'job_name': row['job_name'], 'partition': row['partition'],
            'request_id': row['request_id'], 'command': row['command'], 'cpus': cpus,
            'scheduler_start_epoch': start, 'scheduler_end_epoch': end, 'checked_epoch': now_epoch,
            'submitted_walltime_seconds': wall, 'remaining_wall_seconds': remaining,
            'deadline_seconds': deadline, 'exit_margin_seconds': 60,
            'compute_Slurm_CLI_used': False}


def allocation_from_evidence(scene, approval_path):
    import fcntl
    approval = json.loads(Path(approval_path).read_text(encoding='utf-8'))
    recovery = approval.get('infrastructure_recovery', {})
    sources = recovery.get('source_sha256', {})
    expected_names = {RUNNER, 'scripts/baseline_foundation_20261007/selective_allocation_evidence_v3.py'}
    if recovery.get('version') != 3 or set(sources) != expected_names:
        raise RuntimeError('V3 allocation needs its explicit recovery source receipt')
    for name, expected in sources.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('V3 scheduler recovery source changed: ' + name)
    lock_path = ROOT / 'logs/budget_ledger.lock'
    ledger_path = ROOT / 'logs/budget_ledger.json'
    # Submit wrapper holds this lock through reserve -> sbatch -> durable job ID.
    # Shared read waits for that transaction, not for a separately copied receipt.
    started = time.monotonic()
    with lock_path.open('rb') as handle:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - started >= 15:
                    raise RuntimeError('Submission ledger transaction did not become readable within 15 seconds')
                time.sleep(.1)
        try:
            ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return validate_allocation(scene, approval_path, os.environ, ledger, time.time())
