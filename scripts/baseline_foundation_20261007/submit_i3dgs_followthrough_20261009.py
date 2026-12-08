"""Submit isolated checkpoint validation, with no training or formal replacement."""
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
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['prepare','gpu'])
    mode = p.parse_args().mode
    base = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009'
    if mode == 'gpu':
        if read(base / 'i3dgs/criteria.json')['expected_validation_renders'] != 88:
            raise ValueError('Frozen CPU plan required')
    out = base / ('submission_i3dgs_' + mode)
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'preflight.json', {'jobs': query(['squeue','-u','hyan904','-o','%i %j %T %P %R']),
        'qos': query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
        'new_training': False, 'test_RGB': False, 'exposure_fit': False, 'new_paid_cny': 0})
    stage = 'bf_follow_i3_' + mode + '_1009'
    receipt = claim_submission(stage, read(ROOT / 'logs/budget_ledger.json'), out)
    cmd = [str(ROOT / 'envs/part1/bin/python'), '-B', 'scripts/submit_job.py', '--stage', stage,
        '--cpus', '2' if mode == 'prepare' else '4', '--mem','24G','--time','00:08:00',
        *(['--cpu-only'] if mode == 'prepare' else []), '--', 'bash', 'scripts/part2_run.sh', '-B',
        'scripts/baseline_foundation_20261007/i3dgs_followthrough_20261009.py', mode]
    save(out / 'command.json', cmd)
    child = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    with receipt.open('x') as f: f.write(child.stdout)
    if child.returncode:
        save(out / 'failure.json', {'returncode':child.returncode,'stderr':child.stderr})
        raise RuntimeError('No automatic retry: ' + child.stdout + child.stderr)
    job = json.loads(child.stdout)
    now = datetime.now(timezone(timedelta(hours=8)))
    minutes = (1,4) if mode == 'prepare' else (2,5)
    forecast = {'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
        'dependency_wait':'NONE; GPU only after CPU prepare','computation_minutes':[.5,3] if mode=='prepare' else [1,4],
        'evaluation_export_minutes':[.5,1],'after_resources_minutes':list(minutes),'hard_wall_minutes':8,
        'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in minutes],
        'paid_cny':0,'basis':'8cachedhierarchies,88validationRGBs at256resolution; planning estimate, no training.',
        'remaining_stage':'Interpret all fixed epochs with no test-driven best selection or formal publication.'}
    save(out/'forecast.json',forecast);print(json.dumps(forecast))


if __name__ == '__main__': main()
