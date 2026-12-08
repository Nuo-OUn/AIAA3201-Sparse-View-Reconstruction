"""One approved, in-place queue change for the pending native room job only.

No cancellation, duplicate submission, training/config modification or retry.
The higher price is durably reserved before any scheduler mutation.
"""
import copy
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
import submit_job as budget

OUT = ROOT/'runs/baseline_foundation_20261007/closure_20261008'
JOB = '12942499'
PARTITION = 'emergency_gpua40'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2)
        f.flush()
        import os
        os.fsync(f.fileno())


def validate_approval(a, plan_hash):
    expected = {'human_user_authorized':True, 'job_id':JOB,
                'proposal_sha256':plan_hash, 'maximum_reserved_cny':'2.18',
                'partition':PARTITION, 'qos':PARTITION}
    if (a.get('human_user_authorized') is not True or any(a.get(k) != v for k,v in expected.items())
        or not a.get('human_answer') or not a.get('issued_at')):
        raise ValueError('Explicit cost/queue amendment approval required')


def parse_snapshot(text):
    return dict(token.split('=',1) for token in text.split() if '=' in token)


def validate_job(j, record):
    expected = {'JobId':JOB, 'JobName':'p4_bf_official_gs_room_full',
                'JobState':'PENDING', 'Partition':'i64m1tga40u',
                'QOS':'i64m1tga40u', 'NumCPUs':'4', 'TimeLimit':'01:15:00',
                'Comment':'project4_request_1e7ac8ecddda457991559d0611626a0a'}
    if any(j.get(k) != v for k,v in expected.items()) or not j.get('UserId','').startswith('hyan904('):
        raise ValueError('Job is no longer the approved pending native room allocation')
    if (str(record.get('job_id')) != JOB or record.get('stage') != 'bf_official_gs_room_full'
        or record.get('cpu_only') is not False or record.get('paid') is not True
        or record.get('cpus') != 4 or record.get('walltime_seconds') != 4500
        or record.get('partition') != 'i64m1tga40u' or record.get('cost_actual_cny') is not None
        or budget.money(record.get('cost_reserved_cny')) != Decimal('.73')
        or record.get('status') not in {'PENDING','SUBMITTED'}):
        raise ValueError('Ledger differs from the exact authorized job')
    tres = dict(t.split('=',1) for t in j.get('ReqTRES','').split(',') if '=' in t)
    if tres.get('gres/gpu:a40') != '1' or tres.get('cpu') != '4' or tres.get('mem') != '32G':
        raise ValueError('Unexpected hardware or memory allocation')


def main():
    approval_path = OUT/'room_queue_amendment_approval.json'
    approval = json.loads(approval_path.read_text())
    validate_approval(approval, sha(OUT/'room_queue_proposal.json'))
    if (OUT/'room_queue_amendment.claim.json').exists():
        raise FileExistsError('Previous amendment attempt exists; never retry automatically')
    ledger_path = ROOT/'logs/budget_ledger.json'
    with budget.ledger_lock(ledger_path.with_suffix('.lock')):
        ledger = budget.read_ledger(ledger_path)
        matches = [r for r in ledger['jobs'] if str(r.get('job_id')) == JOB]
        if len(matches) != 1:
            raise ValueError('Ambiguous ledger job')
        record = matches[0]
        raw = budget.query(['scontrol','show','job',JOB,'-o'])
        before = parse_snapshot(raw)
        validate_job(before, record)
        active = budget.current_jobs()
        storage = budget.storage_preflight()
        quota = budget.query(['sacctmgr','-n','-P','show','qos',PARTITION,
                              'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU'])
        partition = budget.query(['scontrol','show','partition',PARTITION,'-o'])
        if PARTITION not in quota or 'State=UP' not in partition:
            raise ValueError('Target QoS/partition not available')
        cap = json.loads((ROOT/'configs/budget.json').read_text())
        if cap.get('enabled') is not True:
            raise ValueError('Paid budget disabled')
        new_commit = budget.committed_cost(ledger)-Decimal('.73')+Decimal('2.18')
        if new_commit > min(Decimal('10'), budget.money(cap['max_total_cny'])):
            raise ValueError('Total paid cap exceeded')
        # A second live guard just before the durable claim narrows the start race.
        validate_job(parse_snapshot(budget.query(['scontrol','show','job',JOB,'-o'])), record)
        save(OUT/'room_queue_amendment.claim.json', {'status':'CLAIMED_NO_RETRY',
             'created_utc':budget.now(), 'approval_sha256':sha(approval_path),
             'ledger_before':copy.deepcopy(ledger), 'scheduler_before':raw,
             'active_jobs':active, 'storage':storage, 'qos':quota, 'partition':partition})
        record.update(cost_reserved_cny='2.18', rate_cny_per_hour='1.74',
                      queue_amendment_status='RESERVED_BEFORE_SCHEDULER_CHANGE',
                      queue_amendment_approval_sha256=sha(approval_path))
        budget.save_ledger(ledger_path, ledger)
        outcome = {'job_id':JOB, 'changed_utc':budget.now(), 'same_job_id':True,
                   'cost_committed_cny':str(new_commit), 'maximum_training_cny':'2.18'}
        try:
            response = budget.slurm(['scontrol','update','JobId='+JOB,'Partition='+PARTITION,'QOS='+PARTITION])
            outcome.update(returncode=response.returncode,stdout=response.stdout,stderr=response.stderr)
            after_raw = budget.query(['scontrol','show','job',JOB,'-o'])
            after = parse_snapshot(after_raw)
            outcome['scheduler_after'] = after_raw
            if response.returncode or after.get('Partition') != PARTITION or after.get('QOS') != PARTITION:
                raise RuntimeError('Change was not unambiguously confirmed; retain higher reservation')
            for key in ('JobId','JobName','UserId','NumCPUs','TimeLimit','ReqTRES','Command','WorkDir','Dependency','Comment'):
                if before.get(key) != after.get(key):
                    raise RuntimeError('Unexpected change in '+key+'; preserve evidence, no retry')
            record.update(partition=PARTITION, queue_amendment_status='CONFIRMED')
            outcome['status'] = 'QUEUE_AMENDED_SAME_JOB'
        except Exception as error:
            record['queue_amendment_status'] = 'UNCONFIRMED_KEEP_HIGHER_RESERVATION'
            outcome.update(status='UNCONFIRMED_NO_RETRY',error=repr(error))
        budget.save_ledger(ledger_path, ledger)
        now = datetime.now(timezone(timedelta(hours=8)))
        outcome['forecast'] = {'recorded_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
            'compute_minutes':[30,60], 'training_hard_cap_minutes':75,
            'evaluation_queue':'UNKNOWN', 'evaluation_minutes':[2,5], 'export_minutes':[1,3],
            'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=n)).isoformat() for n in (33,68)],
            'guarantee':False}
        save(OUT/'room_queue_amendment_receipt.json',outcome)
        print(json.dumps(outcome))
        if outcome['status'] != 'QUEUE_AMENDED_SAME_JOB':
            raise SystemExit(2)


if __name__ == '__main__':
    main()
