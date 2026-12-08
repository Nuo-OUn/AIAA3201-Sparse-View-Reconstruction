"""CPU geometry and bounded GeoQuery combination test, independent outputs."""
import argparse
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
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['cpu', 'gpu'])
    p.add_argument('--retry-storage', action='store_true')
    args = p.parse_args(); mode = args.mode
    base = ROOT / 'runs/baseline_foundation_20261007/remaining_20261009'
    if mode == 'gpu': read(base / 'geoquery_factorial/criteria.json')
    suffix = '_storage_v2' if args.retry_storage else ''
    if args.retry_storage:
        if mode != 'cpu' or read(base / 'submission_extra_cpu/bf_remaining_extra_cpu_1009_submission.json').get('reason') != 'SSD_FREE_ALLOWANCE_HEADROOM_EXHAUSTED':
            raise ValueError('Only a known pre-submission storage rejection is retryable here')
        if read(base / 'storage_v2/receipt.json')['status'] != 'RETAINED_COPY_SHA256_PASS':
            raise ValueError('Verified space recovery required')
    out = base / ('submission_extra_' + mode + suffix)
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'preflight.json', {
        'jobs': query(['squeue', '-u', 'hyan904', '-o', '%i %j %T %P %R']),
        'qos': query(['sacctmgr', '-n', '-P', 'show', 'qos', 'debug', 'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
        'budget_cny': 0, 'download_bytes': 0, 'formal_protocol_changed': False})
    stage = 'bf_remaining_extra_' + mode + '_1009' + suffix
    receipt = claim_submission(stage, read(ROOT / 'logs/budget_ledger.json'), out)
    cmd = [str(ROOT / 'envs/part1/bin/python'), '-B', 'scripts/submit_job.py', '--stage', stage,
        '--cpus', '2' if mode == 'cpu' else '4', '--mem', '16G' if mode == 'cpu' else '24G', '--time', '00:05:00',
        *(['--cpu-only'] if mode == 'cpu' else []), '--', 'bash', 'scripts/baseline_foundation_20261007/remaining_extra_20261009.sh', mode]
    save(out / 'command.json', cmd)
    child = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    with receipt.open('x') as f: f.write(child.stdout)
    if child.returncode:
        save(out / 'failure.json', {'stderr': child.stderr, 'returncode': child.returncode})
        raise RuntimeError('No automatic retry: ' + child.stderr + child.stdout)
    job = json.loads(child.stdout)
    now = datetime.now(timezone(timedelta(hours=8)))
    mins = (1, 4) if mode == 'cpu' else (2, 5)
    forecast = {'job_id': job['job_id'], 'submitted_beijing': now.isoformat(), 'queue_wait': 'UNKNOWN',
        'dependency_wait': 'NONE; all GPU inputs prepared on CPU', 'after_resources_minutes': list(mins),
        'computation_minutes': [0.5, 3] if mode == 'cpu' else [1, 4], 'evaluation_export_minutes': [.5, 1],
        'hard_wall_minutes': 5, 'if_immediate_resources_finish_beijing': [(now + timedelta(minutes=m)).isoformat() for m in mins],
        'basis': 'Existing sampled matches; GeoQuery cached assets and15fixedimage generations; planning allowance, not guaranteed queue prediction.',
        'paid_cny': 0, 'remaining_stage': 'Read-only evidence synthesis and minimum formal repair proposal, no batch formal rerun.'}
    save(out / 'forecast.json', forecast)
    print(json.dumps(forecast))


if __name__ == '__main__': main()
