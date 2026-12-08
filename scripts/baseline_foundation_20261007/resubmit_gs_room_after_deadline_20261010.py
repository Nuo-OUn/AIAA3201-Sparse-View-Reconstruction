"""Recover the approved, never-started GS room run with bounded queue windows.

No trainer, scientific configuration, output directory or acceptance rule changes.
The old submissions and their zero-compute DEADLINE records remain preserved.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009'
OUT = BASE / 'deadline_recovery_20261010_v1'
sys.path.insert(0, str(ROOT / 'scripts'))
from submit_job import query, committed_cost
from co3d_cpu_followthrough import claim_submission
TZ = timezone(timedelta(hours=8))


def submit(kind, parent=None):
    folder = OUT / kind
    folder.mkdir(exist_ok=False)
    paid = kind == 'train'
    stage = 'bf_room_' + kind + '_queue_v2_1010'
    receipt = claim_submission(stage, read(ROOT / 'logs/budget_ledger.json'), folder)
    command = [str(ROOT / 'envs/part1/bin/python'),'-B','scripts/submit_job.py',
        '--stage',stage,'--cpus','4','--mem','32G',
        '--time','01:05:00' if paid else '00:08:00',
        '--queue-wait-minutes','1080' if paid else '1440',
        *(['--paid'] if paid else []), *(['--afterany',parent] if parent else []),
        '--','bash','scripts/baseline_foundation_20261007/followthrough_extra_20261009.sh',
        'full_train' if paid else 'full_eval']
    save(folder / 'command.json',command)
    child = subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    with receipt.open('x',encoding='utf8') as f: f.write(child.stdout)
    save(folder / 'execution.json',{'returncode':child.returncode,'stderr':child.stderr,'automatic_retry':False})
    if child.returncode: raise RuntimeError('Submission failed; preserve claim and inspect: ' + child.stdout + child.stderr)
    result = json.loads(child.stdout)
    now = datetime.now(TZ)
    forecast = {'job_id':result['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
        'dependency':parent,'computation_minutes':[35,50] if paid else [1,4],
        'evaluation_and_export_minutes':[2,5] if paid else [1,1],
        'total_after_resources_minutes':[35,50] if paid else [2,5],
        'evaluation_has_separate_queue':paid,'hard_wall_minutes':65 if paid else 8,
        'maximum_queue_allowance_minutes_from_submission':1080 if paid else 1440,
        'queue_deadline_is_not_ETA':True,'paid_reservation_CNY':float(result['cost_reserved_cny']),
        'basis':'Prior native full2008s and matched short~70s/1000steps; planning range.',
        'if_all_resources_immediate_batch_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in (37,55)] if paid else None,
        'scientific_protocol_changed':False,'automatic_retry':False}
    save(folder / 'forecast.json',forecast)
    print(json.dumps(forecast,ensure_ascii=False),flush=True)
    return result


def main():
    old_ids = ['12960034','12960035']
    raw = query(['sacct','-X','-n','-P','-j',','.join(old_ids),
                 '--format=JobIDRaw,State,ElapsedRaw,Start,End,ExitCode'])
    records = {}
    for line in raw.splitlines():
        row = line.split('|')
        if row[0] in old_ids: records[row[0]] = row[:6]
    if set(records) != set(old_ids) or any(r[1] != 'DEADLINE' or r[2] != '0' or r[3] not in {'None','Unknown'} for r in records.values()):
        raise ValueError('Recovery is only authorized for both never-started DEADLINE jobs')
    approval = read(BASE / 'approval_full_30k_20261010.json')
    plan_path = BASE / 'gs_room/full_execution_plan.json'
    if approval.get('approved') is not True or approval['plan_sha256'] != sha(plan_path):
        raise ValueError('Original user approval and frozen plan must match')
    for name in ('full_project','full_execution_v1','full_evaluation_v1'):
        if (BASE / 'gs_room' / name).exists():
            raise FileExistsError('Existing execution output must be preserved and inspected')
    for row in read(plan_path)['frozen_artifacts']:
        if sha(Path(row['path'])) != row['sha256']:
            raise ValueError('Frozen evidence/source changed: ' + row['path'])
    OUT.mkdir(exist_ok=False)
    reconcile = subprocess.run([str(ROOT / 'envs/part1/bin/python'),'-B','scripts/submit_job.py','--reconcile'],
                               cwd=ROOT,capture_output=True,text=True)
    save(OUT / 'reconcile.json',{'returncode':reconcile.returncode,'stdout':reconcile.stdout,'stderr':reconcile.stderr})
    if reconcile.returncode: raise RuntimeError('Accounting reconciliation failed')
    ledger = read(ROOT / 'logs/budget_ledger.json')
    prior = committed_cost(ledger)
    # Charging all historical project costs to today is a conservative upper
    # bound that also includes pending reservations, even across midnight.
    if prior + Decimal('.63') > Decimal('15'):
        raise ValueError('Conservative daily ceiling exceeded')
    old = [r for r in ledger['jobs'] if str(r.get('job_id')) in old_ids]
    if len(old) != 2 or any(r['cost_actual_cny'] != '0.00' for r in old):
        raise ValueError('Zero-compute previous submissions must have settled zero charge')
    save(OUT / 'preflight.json',{'recorded_beijing':datetime.now(TZ).isoformat(),'old_accounting':raw,
        'old_jobs':old,'old_outputs_present':False,'approval_sha256':sha(BASE / 'approval_full_30k_20261010.json'),
        'plan_sha256':sha(plan_path),'all_frozen_artifacts_unchanged':True,
        'jobs':query(['squeue','-u','hyan904','-o','%i %j %T %P %R']),
        'qos':query(['sacctmgr','-n','-P','show','qos','debug,i64m1tga40u','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
        'prior_all_history_paid_upper_bound_CNY':str(prior),'new_max_paid_CNY':.63,'daily_ceiling_CNY':15,
        'change':'Submission scheduling only: train latest-start18h, evaluation24h absolute allowance. Runtime65/8min unchanged.',
        'scientific_protocol_changed':False,'downloads':False,'formal_retraining':False,'automatic_retry':False})
    parent = submit('train')
    child = submit('eval',parent['job_id'])
    p_deadline = datetime.fromisoformat(next(x.split('=',1)[1] for x in parent['sbatch_command'] if x.startswith('--deadline=')))
    c_deadline = datetime.fromisoformat(next(x.split('=',1)[1] for x in child['sbatch_command'] if x.startswith('--deadline=')))
    gap = (c_deadline-p_deadline).total_seconds()/60-8
    if gap < 290: raise ValueError('Evaluation queue window must extend at least290minutes beyond parent latest-end')
    save(OUT / 'batch.json',{'training_job':parent['job_id'],'evaluation_job':child['job_id'],
        'parent_latest_end_UTC':p_deadline.isoformat(),'child_deadline_UTC':c_deadline.isoformat(),
        'minimum_evaluation_queue_margin_minutes':gap,'deadline_is_not_ETA':True,
        'estimated_runtime_plus_eval_minutes':[37,55],'both_queue_waits':'UNKNOWN',
        'max_new_paid_CNY':.63,'automatic_retry':False,'status':'RESUBMITTED_SAME_APPROVED_PLAN'})


if __name__ == '__main__': main()
