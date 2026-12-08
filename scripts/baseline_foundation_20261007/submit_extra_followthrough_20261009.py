"""Submit bounded followthrough work; long training requires recorded approval."""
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
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['rng', 'storage', 'rotation', 'full_prepare', 'full_train', 'full_eval'])
    p.add_argument('--approval-evidence', type=Path)
    p.add_argument('--afterany')
    a = p.parse_args()
    cpu = a.mode in {'rng', 'storage', 'rotation', 'full_prepare'}
    paid = a.mode == 'full_train'
    base = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009'
    if a.afterany and a.mode != 'full_eval':
        raise ValueError('Only evaluation accepts a training dependency')
    if a.mode == 'full_eval' and not a.afterany:
        if read(base / 'gs_room/full_execution_v1/completed.json')['status'] != 'PASS_COMPLETE_PROJECT_30K_EXECUTION':
            raise ValueError('Verified complete training required before evaluation submission')
    if a.afterany:
        parents = [r for r in read(ROOT / 'logs/budget_ledger.json')['jobs'] if str(r.get('job_id')) == a.afterany]
        if len(parents) != 1 or parents[0]['stage'] != 'bf_extra_full_train_1009':
            raise ValueError('Only this approved full training may parent the evaluation')
    if paid:
        if not a.approval_evidence:
            p.error('User approval for this individual >30 minute experiment is required')
        approval = read(a.approval_evidence)
        if approval.get('approved') is not True or not approval.get('user_message'):
            raise ValueError('Explicit user approval evidence required')
        read(base / 'gs_room/full_execution_plan.json')
    out = base / ('submission_extra_' + a.mode)
    out.mkdir(parents=True, exist_ok=False)
    if paid: save(out / 'approval.json', approval)
    hard = 65 if paid else 8
    save(out / 'preflight.json', {
        'jobs': query(['squeue','-u','hyan904','-o','%i %j %T %P %R']),
        'qos': query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
        'max_new_paid_cny': .63 if paid else 0, 'new_downloads': False,
        'formal_protocol_change': False, 'hard_wall_minutes': hard})
    stage = 'bf_extra_' + a.mode + '_1009'
    receipt = claim_submission(stage, read(ROOT / 'logs/budget_ledger.json'), out)
    cmd = [str(ROOT / 'envs/part1/bin/python'), '-B', 'scripts/submit_job.py',
        '--stage', stage, '--cpus', '2' if cpu else '4', '--mem', '16G' if cpu else '32G',
        '--time', '01:05:00' if paid else '00:08:00',
        *(['--cpu-only'] if cpu else []), *(['--paid'] if paid else []),
        *(['--afterany',a.afterany] if a.afterany else []), '--',
        'bash', 'scripts/baseline_foundation_20261007/followthrough_extra_20261009.sh', a.mode]
    save(out / 'command.json', cmd)
    child = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    with receipt.open('x') as f: f.write(child.stdout)
    if child.returncode:
        save(out / 'failure.json', {'returncode':child.returncode,'stderr':child.stderr})
        raise RuntimeError('No automatic retry: ' + child.stdout + child.stderr)
    job = json.loads(child.stdout)
    now = datetime.now(timezone(timedelta(hours=8)))
    minutes = (1,4) if cpu else ((35,50) if paid else (2,5))
    forecast = {'job_id':job['job_id'], 'submitted_beijing':now.isoformat(),
        'dependency_wait': ('Training job ' + a.afterany + '; estimated35–50min after training allocation') if a.afterany else 'NONE; prerequisites completed', 'queue_wait':'UNKNOWN',
        'after_resources_minutes':list(minutes),
        'if_immediate_resources_finish_beijing':None if a.afterany else [(now+timedelta(minutes=m)).isoformat() for m in minutes],
        'computation_minutes':list(minutes) if paid else ([.5,3] if cpu else [1,4]),
        'evaluation_export_minutes':[2,5] if paid else [.5,1],
        'evaluation_queue_wait':'SEPARATE UNKNOWN' if paid else 'included',
        'hard_wall_minutes':hard, 'max_new_paid_cny':.63 if paid else 0,
        'basis':'Native30k measured2008s; short workers about70s each. Planning estimate, not guaranteed.' if paid else 'CPU artifact analysis or existing39frame official evaluation; planning estimate.',
        'scope':'Independent verification only; no formal baseline replacement'}
    save(out / 'forecast.json', forecast)
    print(json.dumps(forecast))
    if paid:
        # Native Slurm dependency consumes no GPU while training is unfinished.
        # The evaluation worker revalidates completed artifacts before rendering.
        cmd = [sys.executable,'-B',str(Path(__file__)),'full_eval','--afterany',str(job['job_id'])]
        child = subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
        save(out / 'evaluation_submission.json',{'command':cmd,'returncode':child.returncode,
            'stdout':child.stdout,'stderr':child.stderr,'training_job_retained':str(job['job_id']),
            'automatic_retry':False})
        print(child.stdout if child.returncode == 0 else json.dumps({'evaluation':'SUBMISSION_FAILED_TRAINING_STILL_SUBMITTED','stderr':child.stderr}))


if __name__ == '__main__': main()
