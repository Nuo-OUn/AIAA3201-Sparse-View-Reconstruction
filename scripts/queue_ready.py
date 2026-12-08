"""Explicitly prequeue ready Part 1 work on two bounded Slurm GPU chains."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from scripts import controller, submit_job as submit

PRIMARY = Path('/hpc2hdd/home/hyan904/project/Project_4')

def execution_guard():
    if os.name != 'posix' or ROOT.resolve() != PRIMARY.resolve():
        raise ValueError('Execute only in the primary HPC workspace')

def ready(spec):
    path = ROOT / spec['path']
    if not path.is_file():
        return False
    return 'field' not in spec or load_json(path).get(spec['field']) == spec['value']

def snapshot():
    ledger = submit.read_ledger(ROOT / 'logs/budget_ledger.json')
    jobs = submit.current_jobs()
    submit.reconcile(ledger, jobs)  # Read-only reconciliation; wrapper persists on submission.
    return ledger, jobs


def gpu_tails(ledger, jobs, by_name):
    live = {str(j['job_id']): j for j in jobs}
    active = [r for r in ledger['jobs'] if r['status'] not in submit.TERMINAL]
    known = {str(r.get('job_id')): r for r in active}
    if any(j['job_name'].startswith('p4_') and str(j['job_id']) not in known for j in jobs):
        raise ValueError('Untracked Project 4 job; inspect before prequeueing')
    gpu = {str(r.get('job_id')): r for r in active if r.get('cpu_only') is False}
    if any(r['status'] in submit.UNCERTAIN for r in active):
        raise ValueError('Uncertain submission retained; do not retry')
    children, roots = {}, []
    for job_id, row in gpu.items():
        stage = by_name.get(row['stage'])
        job = live.get(job_id)
        if (not stage or row.get('command') != stage['command'] or not job
                or row.get('job_name') != job['job_name']
                or job['partition'] not in ('debug', 'i64m1tga40u')):
            raise ValueError('Active GPU job is not verified Part 1 work')
        details = dict(t.split('=', 1) for t in submit.query(['scontrol', 'show', 'job', job_id, '-o']).split() if '=' in t)
        tres = dict(t.split('=', 1) for t in details.get('ReqTRES', '').split(',') if '=' in t)
        if tres.get('gres/gpu') != '1' or tres.get('gres/gpu:a40') != '1':
            raise ValueError('Each chain requires exactly one A40 per job')
        parent = row.get('afterany_job_id')
        dependency = details.get('Dependency', '')
        if parent in gpu:
            if not re.fullmatch(r'afterany:' + re.escape(parent) + r'(?:\((?:unfulfilled|fulfilled)\))?', dependency):
                raise ValueError('Live Slurm dependency differs from the recorded chain')
            if parent in children:
                raise ValueError('GPU chain fanout is forbidden')
            children[parent] = job_id
        else:
            if dependency != '(null)' and (not parent or not re.fullmatch(r'afterany:' + re.escape(parent) + r'\(fulfilled\)', dependency)):
                raise ValueError('Root has an unresolved or unknown dependency')
            roots.append(job_id)
    if len(roots) != 2:
        raise ValueError('Exactly two existing independent GPU chains are required')
    visited, tails = set(), []
    for root in sorted(roots, key=int):
        node = root
        while True:
            if node in visited:
                raise ValueError('GPU chain cycle detected')
            visited.add(node)
            if node not in children:
                break
            node = children[node]
        if any(r.get('afterany_job_id') == node for r in ledger['jobs']):
            raise ValueError('Tail already has a historical child; inspect before reuse')
        tails.append(node)
    if visited != set(gpu):
        raise ValueError('Unreachable GPU chain or cycle detected')
    return tails


def validate_stages(names, plan, ledger):
    by_name = {s['name']: s for s in plan['stages']}
    for name in names:
        stage = by_name.get(name)
        if not stage or stage.get('cpu_only') or not name.startswith(('smoke_', 'init_', 'train_', 'eval_', 'test_')):
            raise ValueError('Only named GPU stages in the fixed Part 1 plan are allowed')
        attempts = [r for r in ledger['jobs'] if r['stage'] == name]
        if any(r['status'] not in submit.TERMINAL for r in attempts):
            raise ValueError('Requested stage is already active')
        if all(ready(a) for a in stage['outputs']):
            raise ValueError('Requested stage is already complete')
        if not controller.retry_allowed(stage, attempts, plan.get('max_queue_retries', 0)):
            raise ValueError('Requested stage exhausted its bounded retry allowance')
        inputs = stage.get('requires', []) + [a for dep in stage.get('depends', []) for a in by_name[dep]['outputs']]
        if not all(ready(a) for a in inputs):
            raise ValueError('Requested stage inputs or scientific dependencies are not ready')
    return by_name


def _queue(names, execute, result):
    if not 1 <= len(names) <= 4 or len(set(names)) != len(names):
        raise ValueError('Specify one to four distinct stages')
    if execute:
        execution_guard()
    plan = load_json(ROOT / 'configs/pipeline.json')
    plan_hash = sha256(ROOT / 'configs/pipeline.json')
    protocol_hash = sha256(ROOT / 'configs/part1.json')
    budget = load_json(ROOT / 'configs/budget.json')
    if (load_json(ROOT / 'configs/part1.json').get('status') != 'locked'
            or budget.get('enabled') is not True or not 0 < submit.money(budget['max_total_cny']) <= 10):
        raise ValueError('Locked Part 1 and an enabled budget of at most CNY 10 are required')
    result.update(status='PLANNED', execute=execute, plan_sha256=plan_hash)
    receipt = ROOT / 'logs/submissions' / ('queue_ready_' + uuid.uuid4().hex + '.json')
    result['receipt'] = str(receipt) if execute else None
    planned = submit.Decimal('0')
    tails = None
    for i, name in enumerate(names):
        if sha256(ROOT / 'configs/pipeline.json') != plan_hash or sha256(ROOT / 'configs/part1.json') != protocol_hash:
            raise ValueError('Plan or protocol changed during prequeueing')
        ledger, jobs = snapshot()
        by_name = validate_stages(names[i:] if execute else names, plan, ledger)
        live_tails = gpu_tails(ledger, jobs, by_name)
        if len(jobs) + (0 if execute else i) >= 7:
            raise ValueError('Keep total user jobs at or below seven')
        if execute or tails is None:
            tails = live_tails
        stage, predecessor = by_name[name], tails[i % 2]
        paid = bool(stage.get('formal')) or not stage.get('prefer_debug')
        seconds = submit.parse_time(stage['time'])
        reserve = submit.charge(seconds, submit.Decimal('.50') + submit.Decimal('.02') * stage.get('cpus', 4)) if paid else submit.Decimal('0')
        if submit.committed_cost(ledger) + (0 if execute else planned) + reserve > submit.money(budget['max_total_cny']):
            raise ValueError('Prequeue reservations exceed the Part 1 budget')
        command = [sys.executable, str(ROOT / 'scripts/submit_job.py'), '--stage', name, '--time', stage['time'],
                   '--cpus', str(stage.get('cpus', 4)), '--mem', stage.get('mem', '32G'),
                   '--queue-wait-minutes', '1440', '--afterany', predecessor]
        command += (['--paid'] if paid else []) + ['--', *stage['command']]
        row = {'stage': name, 'afterany_job_id': predecessor, 'reserved_cny': str(reserve),
               'forecast': controller.stage_forecast(stage, ledger), 'command': command}
        row['forecast']['queue_wait'] = f'Wait for afterany:{predecessor}, then unknown scheduler wait; 1440-minute latest-start allowance includes dependency wait and is not extended automatically.'
        if execute:
            code = None
            try:
                completed = subprocess.run(command, capture_output=True, text=True, timeout=100)
                code = completed.returncode
                response = json.loads(completed.stdout)
                if not isinstance(response, dict) or response.get('status') not in ('SUBMITTED', 'BLOCKED', 'UNKNOWN_SUBMISSION') or (response['status'] == 'SUBMITTED' and not re.fullmatch(r'\d+', str(response.get('job_id', '')))):
                    raise ValueError('Unexpected wrapper response schema')
            except (ValueError, subprocess.TimeoutExpired, OSError) as error:
                response = {'status': 'UNKNOWN_SUBMISSION', 'reason': type(error).__name__ + '; inspect ledger before retry'}
            row['response'] = response
            row['job_id'] = response.get('job_id')
            result['status'] = response['status']
        result['stages'].append(row)
        if execute:
            result['updated_at'] = datetime.now(timezone.utc).isoformat()
            atomic_json(receipt, result)
            if code != 0 or response.get('status') != 'SUBMITTED':
                break
        else:
            tails[i % 2] = 'planned:' + name
            planned += reserve
    return result


def queue(names, execute=False):
    result = {'status': 'BLOCKED', 'stages': []}
    try:
        return _queue(names, execute, result)
    except (ValueError, OSError, subprocess.TimeoutExpired, submit.Blocked) as error:
        result.update(status='PARTIAL_BLOCKED' if result['stages'] else 'BLOCKED', reason=str(error))
        if execute and result.get('receipt'):
            atomic_json(Path(result['receipt']), result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stages', nargs='+', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    try:
        result = queue(args.stages, args.execute)
    except (ValueError, OSError, subprocess.TimeoutExpired, submit.Blocked) as error:
        result = {'status': 'BLOCKED', 'reason': str(error)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] in ('PLANNED', 'SUBMITTED') else 3


if __name__ == '__main__':
    sys.exit(main())
