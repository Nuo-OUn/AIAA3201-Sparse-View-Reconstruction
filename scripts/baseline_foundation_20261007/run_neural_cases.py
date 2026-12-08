"""Bounded sequential VGGT and Omega probes in independent processes."""
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
out = root/'runs/baseline_foundation_20261007/neural'
started = time.monotonic()
failures = []
for method in ('vggt','vggt_omega'):
    remaining = 840-(time.monotonic()-started)
    if remaining < 20:
        raise TimeoutError('Bounded neural validation allocation exhausted')
    with (out/(method+'_process.log')).open('x') as stream:
        result = subprocess.run([sys.executable,'-B',str(root/'scripts/baseline_foundation_20261007/neural_checks.py'),
                                 '--mode','gpu','--method',method],cwd=root,stdout=stream,stderr=subprocess.STDOUT,timeout=remaining)
    print(method,result.returncode,flush=True)
    if result.returncode:
        failures.append(method)
if failures:
    raise RuntimeError('Preserved failures: '+', '.join(failures))
