"""Run four frozen, independent diagnostics with a single bounded allocation."""
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/i3dgs_cases'
CASES = ('re10k_full_strict', 're10k_sparse_strict', 'dl3dv_native_internal', 'dl3dv_strict_internal')
started = time.monotonic()
errors = []
for case in CASES:
    remaining = 840 - (time.monotonic() - started)
    if remaining < 20:
        raise TimeoutError('Bounded diagnostic allocation exhausted')
    with (BASE / case / 'process.log').open('x') as log:
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/baseline_foundation_20261007/i3dgs_foundation.py'),
                                 '--mode', 'run', '--case', case], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                timeout=remaining, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    print(case, result.returncode, flush=True)
    if result.returncode:
        errors.append(case)
if errors:
    raise RuntimeError('Preserved failures: ' + ', '.join(errors))
