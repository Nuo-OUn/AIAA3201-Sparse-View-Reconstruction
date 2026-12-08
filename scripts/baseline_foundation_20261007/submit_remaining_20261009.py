"""Bounded independent diagnostics; no formal rerun or automatic retry."""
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
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'gpu'])
    mode = parser.parse_args().mode
    base = ROOT / 'runs/baseline_foundation_20261007/remaining_20261009'
    if mode == 'gpu':
        for p in ['i3dgs/criteria.json', 'gs_repeats/criteria.json',
                  *[f'gs_repeats/{g}/preflight.json' for g in ('native_a', 'native_b', 'project')]]:
            read(base / p)
    out = base / ('submission_' + mode)
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'preflight.json', {
        'jobs': query(['squeue', '-u', 'hyan904', '-o', '%i %j %T %P %R']),
        'qos': query(['sacctmgr', '-n', '-P', 'show', 'qos', 'debug', 'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
        'authorization': 'User2026-10-09: continue all feasible validation; modest extra spending allowed, avoid daily amounts substantially above ten-plus yuan. Conservative interpretation max15CNY/day, prefer free debug. No formal protocol/merge/rerun authorization inferred.',
        'budget_for_this_job_cny': 0, 'network_downloads': False,
        'formal_results_modified': False})
    stage = 'bf_remaining_' + mode + '_1009'
    receipt = claim_submission(stage, read(ROOT / 'logs/budget_ledger.json'), out)
    command = [str(ROOT / 'envs/part1/bin/python'), '-B', 'scripts/submit_job.py', '--stage', stage,
               '--cpus', '2' if mode == 'prepare' else '4', '--mem', '16G' if mode == 'prepare' else '32G',
               '--time', '00:08:00' if mode == 'prepare' else '00:18:00',
               *(['--cpu-only'] if mode == 'prepare' else []), '--', 'bash',
               'scripts/baseline_foundation_20261007/remaining_20261009.sh', mode]
    save(out / 'command.json', command)
    child = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    with receipt.open('x') as stream:
        stream.write(child.stdout)
    if child.returncode:
        save(out / 'failure.json', {'returncode': child.returncode, 'stderr': child.stderr})
        raise RuntimeError('No automatic retry: ' + child.stderr + child.stdout)
    job = json.loads(child.stdout)
    now = datetime.now(timezone(timedelta(hours=8)))
    mins = (1, 4) if mode == 'prepare' else (6, 15)
    forecast = {'job_id': job['job_id'], 'submitted_beijing': now.isoformat(), 'queue_wait': 'UNKNOWN',
        'dependency_wait': 'NONE; CPU prepared before GPU submission',
        'computation_minutes': [0.5, 3] if mode == 'prepare' else [5, 14], 'evaluation_export_minutes': [0.5, 1],
        'after_resources_minutes': list(mins), 'hard_wall_minutes': 8 if mode == 'prepare' else 18,
        'if_immediate_resources_finish_beijing': [(now + timedelta(minutes=m)).isoformat() for m in mins],
        'basis': 'Planning range from prior native diagnostic runtimes; 2 i3dgs reconstructions plus short finetune, 6 GS short workers. Not a scheduler prediction.',
        'paid_cny': 0, 'partition': 'debug', 'remaining_stage': 'Independent factor/CPU checks and evidence report; no promise of full numerical equivalence.'}
    save(out / 'forecast.json', forecast)
    print(json.dumps(forecast))


if __name__ == '__main__':
    main()
