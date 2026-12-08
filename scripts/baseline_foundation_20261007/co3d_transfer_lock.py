"""Hold the shared HPC download lock while one approved local CPU fallback runs."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from co3d_full_assets import BASE

with (BASE/'fetch.lock').open('a') as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = subprocess.check_output(['/opt/slurm/bin/sacct', '-X', '-n', '-P', '-j', '12942905',
                                      '--format=JobID,State,ElapsedRaw'], text=True)
    rows = [line.split('|') for line in output.splitlines() if line.startswith('12942905|')]
    if len(rows) != 1 or rows[0][1] != 'FAILED':
        raise ValueError('Original CPU attempt must be conclusively failed before local transfer')
    ledger = BASE/'network_reservations.jsonl'
    print(json.dumps({'status': 'HPC_DOWNLOAD_LOCK_HELD', 'accounting': output,
                      'ledger': ledger.read_text() if ledger.exists() else ''}), flush=True)
    # EOF on parent death releases the OS lock; no GPU or CPU-intensive work.
    if sys.stdin.readline().strip() != 'RELEASE_AFTER_SYNC':
        raise RuntimeError('Transfer ended without confirmed evidence synchronization; review before resuming')
