"""One bounded CPU input audit, then at most one approved-budget native GPU job.

Call --submit-cpu only after exact full-data import; no waiting/download/retry.
The GPU is never allocated until the independent CPU preparation succeeds.
"""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/baseline_foundation_20261007'
JOBS = BASE/'jobs'
PYTHON = ROOT/'envs/part1/bin/python'
TERMINAL = {'COMPLETED','CANCELLED','FAILED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY',
            'PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
PENDING = {'SUBMITTED','PENDING','RUNNING','COMPLETING','CONFIGURING','SUSPENDED',
           'REQUEUED','REQUEUE_FED','REQUEUE_HOLD','RESIZING','SIGNALING','STAGE_OUT'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def save(path, value):
    with Path(path).open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def run(args):
    return subprocess.run(args,cwd=ROOT,capture_output=True,text=True,check=True)


def budget(ledger, known):
    rows=ledger['jobs']
    if not isinstance(rows,list) or not all(isinstance(r,dict) for r in rows):
        raise ValueError('Malformed budget ledger')
    known=[str(job) for job in known]
    if len(known)!=len(set(known)) or any(not job or job=='None' for job in known):
        raise ValueError('Ambiguous known validation IDs')
    by_id={}
    for row in rows:
        job=row.get('job_id')
        if job is not None:
            job=str(job)
            if not job or job in by_id:raise ValueError('Duplicate/invalid ledger job ID')
            by_id[job]=row
    if not set(known)<=set(by_id):
        raise ValueError('Missing previously accounted validation job')
    used,reserved=83,0  # Previously preserved pre-foundation smoke allocation.
    included=[]
    for r in rows:
        if type(r.get('cpu_only')) is not bool:
            raise ValueError('Ambiguous CPU/GPU budget scope')
        if r['cpu_only']:
            continue
        # Unknown GPU outcomes anywhere in the ledger block new allocation,
        # even when no job ID or recognizable bf_ stage was returned.
        status=r.get('status')
        if status in {'SUBMITTING','UNKNOWN_SUBMISSION'}:
            raise ValueError('Unknown allocation outcome blocks additional compute')
        stage=r.get('stage')
        if not isinstance(stage,str) or not stage or status not in TERMINAL|PENDING:
            raise ValueError('Ambiguous GPU stage/status scope')
        job=str(r.get('job_id'))
        if job=='None' or not job:raise ValueError('Missing GPU job ID')
        if job not in known and not stage.startswith('bf_'):
            continue  # Explicitly outside this foundation-validation scope.
        settled=status in TERMINAL and r.get('cost_actual_cny') is not None
        key='elapsed_seconds' if settled else 'walltime_seconds'
        seconds=r.get(key)
        if type(seconds) is not int or seconds<0 or (not settled and seconds==0):
            raise ValueError('Missing/invalid accounted GPU seconds: '+key)
        if settled:
            used+=seconds
        else:
            reserved+=seconds
        included.append({'job_id':job,'stage':stage,'status':status,
                         'seconds':seconds,'accounting':'actual' if settled else 'reserved'})
    if used+reserved+1800>10800:
        raise ValueError('3GPU-hour cap cannot accommodate full30minute rounded reservation')
    return {'actual_gpu_seconds':used,'pending_reserved_gpu_seconds':reserved,
            'new_gpu_reservation_seconds':1800,'limit_seconds':10800,
            'scope':'known snapshot IDs union all bf_ GPU records; any unknown GPU outcome blocks',
            'included_jobs':included}


def reject_existing_stage(ledger,stage):
    rows=ledger['jobs']
    if not isinstance(rows,list) or not all(isinstance(r,dict) and isinstance(r.get('stage'),str) for r in rows):
        raise ValueError('Ambiguous stage ledger; no submission allowed')
    if any(row['stage']==stage for row in rows):
        raise FileExistsError('Stage already recorded, including terminal/ambiguous outcomes: '+stage)


def claim_submission(stage,ledger,directory):
    if not isinstance(stage,str) or not stage or not stage.replace('_','').isalnum():
        raise ValueError('Invalid submission stage')
    reject_existing_stage(ledger,stage)
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    receipt=directory/(stage+'_submission.json')
    if receipt.exists() or receipt.is_symlink():
        raise FileExistsError('Never submit an existing/ambiguous stage again')
    claim=directory/(stage+'_submission.claim.json')
    descriptor=os.open(claim,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(descriptor,'w',encoding='utf8') as stream:
        json.dump({'stage':stage,'status':'CLAIMED_NO_AUTOMATIC_RETRY',
                   'created_utc':datetime.now(timezone.utc).isoformat()},stream,indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    return receipt  # The claim remains after every success, failure or crash.


def submit(stage, command, cpu):
    ledger_path=ROOT/'logs/budget_ledger.json'
    receipt=claim_submission(stage,read(ledger_path),JOBS)
    reject_existing_stage(read(ledger_path),stage)
    args=[str(PYTHON),'-B','scripts/submit_job.py','--stage',stage,'--cpus','2' if cpu else '4',
          '--mem','32G','--time','00:25:00' if cpu else '00:29:30']
    if cpu:args.append('--cpu-only')
    environment=os.environ.copy()
    if not cpu:
        # Do not export the CPU audit's empty visibility mask into the new job.
        # Slurm will set visibility for the newly allocated single GPU.
        environment.pop('CUDA_VISIBLE_DEVICES',None)
    result=subprocess.run(args+['--']+command,cwd=ROOT,capture_output=True,text=True,env=environment)
    # Preserve even a rejected/ambiguous submission. No automatic retries.
    with receipt.open('x',encoding='utf8') as stream:
        stream.write(result.stdout)
        stream.flush()
        os.fsync(stream.fileno())
    if result.returncode:
        raise RuntimeError('Submission rejected; retained receipt and no retry: '+result.stderr)
    data=json.loads(result.stdout)
    if data['status']!='SUBMITTED':raise ValueError('Expected a submitted job')
    ledger=read(ROOT/'logs/budget_ledger.json')
    row=next(r for r in ledger['jobs'] if str(r.get('job_id'))==data['job_id'])
    forecast={'job_id':data['job_id'],'actual_submitted_utc':row['submitted_at'],
        'actual_submitted_beijing':datetime.fromisoformat(row['submitted_at']).astimezone(timezone(timedelta(hours=8))).isoformat(),
        'queue_wait':'UNKNOWN; no claim about exact start',
        'compute_minutes':[5,20] if cpu else [10,28],
        'evaluation_and_export_minutes':[1,3] if cpu else [0,1],
        'hard_allocation_minutes':25 if cpu else 30,'paid_cny':0,
        'next_stage':'GPU only after successful CPU input freeze and3hbudget gate' if cpu else 'Independent result inspection; no score-based automatic retry',
        'planning_only':True,'basis':'CPU41-category raw/native replay plus5GBcheckpoint hash; GPU scaled from6sequence30.49s small run, exact full throughput unknown.'}
    save(JOBS/(stage+'_forecast.json'),forecast)
    print(json.dumps({'submission':data,'forecast':forecast}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['submit-cpu','prepare-and-submit-gpu'],required=True)
    args=parser.parse_args()
    completed=read(BASE/'official_vggt_co3d_full/complete.json')
    if completed['status']!='ALL_SELECTED_INPUTS_VERIFIED':raise ValueError('Full data missing')
    approved=read(BASE/'official_gs_room/full_approval.json')
    if approved['status']!='APPROVED' or approved['total_validation_budget_gpu_seconds']!=10800:
        raise PermissionError('Explicit3GPU-hour amendment required')
    if args.mode=='submit-cpu':
        command=['env','CUDA_VISIBLE_DEVICES=','PYTHONDONTWRITEBYTECODE=1','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1',
                 str(PYTHON),'-B',str(Path(__file__).resolve()),'--mode','prepare-and-submit-gpu']
        submit('bf_vggt_full41_cpu_audit',command,True)
    else:
        if not __import__('os').environ.get('SLURM_JOB_ID'):raise RuntimeError('CPU audit requires allocation')
        validator='scripts/baseline_foundation_20261007/co3d_full_native_validate.py'
        for mode in ['prepare','check']:
            result=run([str(PYTHON),'-B',validator,'--mode',mode,'--label','v2'])
            print(result.stdout,flush=True)
        run([str(PYTHON),'-B','scripts/submit_job.py','--reconcile'])
        snapshot=read(JOBS/'omega_contrast_completed/accounting_preservation.json')
        gate=budget(read(ROOT/'logs/budget_ledger.json'),[r['job_id'] for r in snapshot['jobs']])
        save(JOBS/'vggt_full41_budget_gate.json',gate)
        submit('bf_vggt_official_full41',[str(PYTHON),'-B',validator,'--mode','gpu','--label','v2','--time-limit-seconds','1700'],False)


if __name__=='__main__':main()
