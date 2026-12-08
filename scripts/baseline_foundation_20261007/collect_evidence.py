"""Read-only accounting/source checks; preserve each named evidence snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone
from decimal import Decimal

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--jobs', nargs='+', required=True)
    args = parser.parse_args()
    if not args.snapshot.replace('_','').isalnum():
        raise ValueError('Snapshot label must be alphanumeric/underscore')
    out = BASE / 'jobs' / args.snapshot
    out.mkdir(parents=True, exist_ok=False)
    command = ['/opt/slurm/bin/sacct', '-j', ','.join(args.jobs), '-n', '-X', '-P', '--format=JobIDRaw,State,ElapsedRaw,AllocCPUS,AllocTRES,Submit,Start,End']
    raw = subprocess.check_output(command, text=True)
    rows = []
    for line in raw.splitlines():
        job,state,elapsed,cpus,tres,submitted,start,end = line.split('|')[:8]
        if job not in args.jobs:
            continue
        resources = dict(item.split('=',1) for item in tres.split(',') if '=' in item)
        rows.append(dict(job_id=job,state=state,elapsed_seconds=int(elapsed),gpu_seconds=int(elapsed)*int(resources.get('gres/gpu','0')),
                         resources=resources, submitted_beijing=submitted,start_beijing=start,end_beijing=end))
    ledger = json.loads((ROOT/'logs/budget_ledger.json').read_text())
    records = [row for row in ledger['jobs'] if str(row.get('job_id')) in args.jobs]
    full_approval_path = BASE/'official_gs_room/full_approval.json'
    budget_gpu_seconds = 7200
    if full_approval_path.is_file():
        full_approval = json.loads(full_approval_path.read_text())
        if full_approval['status'] != 'APPROVED' or full_approval['total_validation_budget_gpu_seconds'] != 10800:
            raise ValueError('Unknown validation budget amendment')
        budget_gpu_seconds = 10800
    paid_records = [r for r in records if Decimal(r.get('cost_reserved_cny','0')) != 0]
    if paid_records and (not full_approval_path.is_file() or any(r['stage'] != 'bf_official_gs_room_full' for r in paid_records)):
        raise ValueError('Paid validation outside the explicitly approved full-room allocation')
    paid_actual = sum((Decimal(r.get('cost_actual_cny') or '0') for r in paid_records), Decimal(0))
    paid_committed = sum((Decimal(r.get('cost_actual_cny') or r['cost_reserved_cny']) for r in paid_records), Decimal(0))
    for source in (ROOT/'logs').iterdir():
        if source.suffix in ('.out','.err') and any(source.name.endswith('-'+job+source.suffix) for job in args.jobs):
            (out/source.name).write_bytes(source.read_bytes())
    original = json.loads((ROOT/'runs/validation_stage01_20261007/freeze/hpc_before.json').read_text())
    diffs = []
    for name,entry in original['files'].items():
        path = ROOT/name
        actual = sha(path) if path.is_file() else None
        if actual != entry['sha256']:
            diffs.append(dict(path=name,old=entry['sha256'],actual=actual))
    integration_path = BASE/'selective_rerun/approved_integration_receipt.json'
    approved_changes = []
    unexplained = list(diffs)
    integration_evidence = None
    if integration_path.is_file():
        integration = json.loads(integration_path.read_text())
        if integration['status'] != 'APPROVED_EXACT_PATCH_INTEGRATED_BOTH_HOSTS':
            raise ValueError('Unknown source integration status')
        integration_evidence = dict(path=str(integration_path.relative_to(ROOT)),sha256=sha(integration_path))
        for change in diffs:
            name = change['path']
            backup = integration['per_host_receipts']['hpc']['backups'].get(name)
            if (change['old'] == integration['source_before_sha256'].get(name)
                and change['actual'] == integration['source_after_sha256'].get(name)
                and backup and sha(ROOT/backup['path']) == change['old'] == backup['sha256']):
                approved_changes.append({**change,'retained_original':backup['path']})
                unexplained.remove(change)
    result = dict(recorded_utc=datetime.now(timezone.utc).isoformat(),timezone='Asia/Shanghai',command=command,raw=raw,jobs=rows,
                  submission_receipts=records,source_preservation=dict(files=len(original['files']),changed=diffs,
                      approved_changes=approved_changes,unexplained_changes=unexplained,integration_evidence=integration_evidence,
                      status='PASS' if not unexplained else 'FAIL'),
                  prior_stage01_gpu_seconds=83,new_gpu_seconds=sum(x['gpu_seconds'] for x in rows),budget_gpu_seconds=budget_gpu_seconds,
                  total_validation_gpu_seconds=83+sum(x['gpu_seconds'] for x in rows),paid_new_cny=str(paid_actual),
                  paid_committed_cny=str(paid_committed),running_or_pending=[x['job_id'] for x in rows if x['state'] in ('RUNNING','PENDING','CONFIGURING','COMPLETING')])
    with (out/'accounting_preservation.json').open('x') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('raw','jobs','submission_receipts','command')}))


if __name__ == '__main__':
    main()
