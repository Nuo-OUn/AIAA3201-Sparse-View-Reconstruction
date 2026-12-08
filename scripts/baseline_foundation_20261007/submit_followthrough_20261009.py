"""Bounded short tests only; long experiment is separately gated."""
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
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['gs_prepare', 'gs_short'])
    mode = p.parse_args().mode
    cpu = mode.endswith('prepare')
    base = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009'
    if not cpu:
        if read(base / 'gs_room/bridge_audit.json')['status'] != 'PASS_CPU_BRIDGE':
            raise ValueError('Complete CPU bridge required')
    out = base / ('submission_' + mode)
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'preflight.json', {
        'jobs': query(['squeue', '-u', 'hyan904', '-o', '%i %j %T %P %R']),
        'qos': query(['sacctmgr', '-n', '-P', 'show', 'qos', 'debug', 'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
        'budget_cny': 0, 'downloads': False, 'formal_protocol_changed': False})
    stage = 'bf_follow_' + mode + '_1009'
    receipt = claim_submission(stage, read(ROOT / 'logs/budget_ledger.json'), out)
    cmd = [str(ROOT / 'envs/part1/bin/python'), '-B', 'scripts/submit_job.py', '--stage', stage,
        '--cpus', '2' if cpu else '4', '--mem', '16G' if cpu else '32G', '--time', '00:08:00' if cpu else '00:12:00',
        *(['--cpu-only'] if cpu else []), '--', 'bash', 'scripts/baseline_foundation_20261007/followthrough_20261009.sh', mode]
    save(out / 'command.json', cmd)
    child = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    with receipt.open('x') as f: f.write(child.stdout)
    if child.returncode:
        save(out / 'failure.json', {'stderr': child.stderr, 'returncode': child.returncode})
        raise RuntimeError('No automatic retry: ' + child.stderr + child.stdout)
    job = json.loads(child.stdout)
    now = datetime.now(timezone(timedelta(hours=8)))
    minutes = (1, 4) if cpu else (4, 8)
    forecast = {'job_id': job['job_id'], 'submitted_beijing': now.isoformat(), 'queue_wait': 'UNKNOWN',
        'dependency_wait': 'NONE; CPU prepared first', 'computation_minutes': [.5, 3] if cpu else [3, 7],
        'evaluation_export_minutes': [.5, 1], 'after_resources_minutes': list(minutes),
        'if_immediate_resources_finish_beijing': [(now + timedelta(minutes=m)).isoformat() for m in minutes],
        'hard_wall_minutes': 8 if cpu else 12, 'paid_cny': 0,
        'basis': 'Previous native1000steps63seconds; three full-resolution workers plus source/firststate checks. Planning range.',
        'remaining_stage': 'Full30k experiment not submitted; requires short gates and over30min approval.'}
    save(out / 'forecast.json', forecast)
    print(json.dumps(forecast))


if __name__ == '__main__': main()
