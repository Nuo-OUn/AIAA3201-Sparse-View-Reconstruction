"""One bounded CPU-only acceptance run; no download, training or retry."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from submit_job import query
from co3d_cpu_followthrough import claim_submission, read, save


def main():
    base = ROOT / 'runs/baseline_foundation_20261007'
    result = read(base / 'closure_20261008/geoquery_native/native_full_v1/execution/result.json')
    if result['status'] != 'NATIVE_60K_EXECUTION_PASS_CPU_OUTPUT_AUDIT_PENDING':
        raise ValueError('Complete native execution required')
    out = base / 'closure_20261009/geoquery_full_audit_job_v1'
    out.mkdir(exist_ok=False)
    save(out / 'preflight.json', {
        'native_accounting': query(['sacct', '-X', '-n', '-P', '-j', '12954709', '--format=JobID,State,Start,End,ElapsedRaw,ExitCode,AllocTRES']),
        'jobs': query(['squeue', '-u', 'hyan904', '-o', '%i %j %T %R']),
        'qos': query(['sacctmgr', '-n', '-P', 'show', 'qos', 'debug', 'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU'])})
    stage = 'bf_geo_full_accept_cpu'
    receipt = claim_submission(stage, read(ROOT / 'logs/budget_ledger.json'), out)
    command = [str(ROOT / 'envs/part1/bin/python'), '-B', 'scripts/submit_job.py', '--stage', stage,
               '--cpu-only', '--cpus', '2', '--mem', '12G', '--time', '00:15:00', '--',
               'bash', 'scripts/baseline_foundation_20261007/geoquery_full_output_audit_20261009.sh']
    child = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    with receipt.open('x') as stream:
        stream.write(child.stdout)
    if child.returncode:
        raise RuntimeError('No automatic retry: ' + child.stderr + child.stdout)
    job = json.loads(child.stdout)
    now = datetime.now(timezone(timedelta(hours=8)))
    forecast = {'job_id': job['job_id'], 'submitted_beijing': now.isoformat(), 'queue_wait': 'UNKNOWN',
                'computation_minutes': [2, 7], 'export_minutes': [0.1, 1],
                'duration_after_resources_minutes': [3, 8], 'hard_wall_minutes': 15,
                'basis': 'Prior39image audit8seconds; full1170references and3checkpoints with additional image decoding. Conservative estimate, not measured full throughput.',
                'if_immediate_resources_finish_beijing': [(now + timedelta(minutes=m)).isoformat() for m in (3, 8)],
                'GPU_seconds': 0, 'paid_cny': 0, 'no_downloads': True, 'automatic_retry': False,
                'remaining_stage': 'Local evidence export/report update after CPU acceptance; no new GPU run.'}
    save(out / 'forecast.json', forecast)
    print(json.dumps(forecast))


if __name__ == '__main__':
    main()
