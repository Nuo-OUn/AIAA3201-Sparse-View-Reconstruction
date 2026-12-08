"""CPU-only evidence for scheduler preflight; never accesses model or data."""
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[2]
out = root / 'runs/baseline_foundation_20261007/selective_rerun/scheduler_runtime_probe.json'
job = os.environ.get('SLURM_JOB_ID', '')
if not job.isdigit():
    raise RuntimeError('Use a CPU Slurm allocation')
records = []
for command in [['/opt/slurm/bin/scontrol', 'show', 'job', '-o', job],
                ['/usr/bin/ldd', '/opt/slurm/bin/scontrol']]:
    process = subprocess.run(command, capture_output=True, text=True, timeout=20)
    records.append({'command': command, 'returncode': process.returncode,
                    'stdout': process.stdout, 'stderr': process.stderr})
result = {'job_id': job, 'gpu_requested': False,
          'environment': {k: v for k, v in os.environ.items() if k.startswith('SLURM_')
                          and not any(s in k for s in ('TOKEN', 'SECRET', 'CREDENTIAL'))},
          'checks': records}
with out.open('x') as stream:
    json.dump(result, stream, indent=2)
print(json.dumps(result))
