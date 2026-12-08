"""Reuse the tested segmented downloader directly on an allocated HPC CPU.

One25minute source window, existing append-only5GB ledger and OS lock. There
is no local-PC dependency, no retry, and no GPU allocation during downloading.
"""
import argparse
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import co3d_full_assets as source
import co3d_parallel_rgb_v3 as parallel
from co3d_cpu_followthrough import claim_submission,read,save

ROOT=source.ROOT
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/co3d_cap5_hpc_resume_v1'
APPROVAL=OUT.parent/'co3d_cap_amendment_approval.json'


def spent():
    return sum(json.loads(line)['reserved_bytes'] for line in (source.BASE/'network_reservations.jsonl').read_text().splitlines())


def execute():
    import fcntl
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('Download requires CPU allocation')
    cap,digest=parallel.approved_cap(APPROVAL)
    with (source.BASE/'fetch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        initial=spent();start=time.monotonic()
        result={'job_id':os.environ['SLURM_JOB_ID'],'status':'INCOMPLETE','initial_reserved_bytes':initial,
                'cap_bytes':cap,'approval_sha256':digest,'HPC_CPU_only':True,'automatic_retry':False}
        try:
            parallel.fetch_rgb_parallel(source.BASE/'approval.json',amendment=APPROVAL,
                deadline_monotonic=start+25*60,lock_alive=lambda:not lock.closed,max_workers=8)
            if read(source.BASE/'complete.json')['status']!='ALL_SELECTED_INPUTS_VERIFIED':
                raise ValueError('Full exact input coverage missing')
            result['status']='COMPLETE_ALL41_CATEGORIES'
        except Exception as exc:
            result['error']=type(exc).__name__+': '+str(exc)
            raise
        finally:
            result.update(final_reserved_bytes=spent(),elapsed_seconds=time.monotonic()-start)
            save(OUT/'download_result.json',result)
            print(json.dumps(result),flush=True)
    # A fresh CPU allocation performs independent raw/native sampling replay.
    # That reviewed controller submits one bounded GPU job only after success.
    follow=subprocess.run([str(ROOT/'envs/part1/bin/python'),'-B',
        'scripts/baseline_foundation_20261007/co3d_cpu_followthrough.py','--mode','submit-cpu'],
        cwd=ROOT,capture_output=True,text=True)
    save(OUT/'followthrough_submission.json',{'returncode':follow.returncode,'stdout':follow.stdout,'stderr':follow.stderr})
    print(follow.stdout,flush=True)
    if follow.returncode:raise RuntimeError('Followthrough submission stopped without retry')


def submit():
    sys.path.insert(0,str(ROOT/'scripts'))
    from submit_job import query
    cap,digest=parallel.approved_cap(APPROVAL)
    OUT.mkdir(exist_ok=False)
    save(OUT/'preflight.json',{'jobs':query(['squeue','-u','hyan904','-o','%i %j %T %R']),
        'qos':query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
        'approved_cap':cap,'approval_sha256':digest,'reserved_before_submission':spent(),
        'transport_implementation':'unchanged tested co3d_parallel_rgb_v3.py',
        'transport_sha256':parallel.file_sha(parallel.__file__)})
    stage='bf_vggt_cap5_hpc_download'
    receipt=claim_submission(stage,read(ROOT/'logs/budget_ledger.json'),OUT)
    command=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
        '--cpu-only','--cpus','2','--mem','12G','--time','00:28:00','--',
        'env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','PYTHONDONTWRITEBYTECODE=1',
        'timeout','--signal=TERM','--kill-after=15s','1630s',str(ROOT/'envs/part1/bin/python'),'-B',
        str(Path(__file__).resolve()),'run']
    child=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    with receipt.open('x') as f:f.write(child.stdout)
    if child.returncode:raise RuntimeError('No automatic retry: '+child.stdout+child.stderr)
    job=json.loads(child.stdout);now=datetime.now(timezone(timedelta(hours=8)))
    forecast={'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
        'download_compute_minutes':[5,25],'download_export_minutes':[0,1],
        'if_immediate_resources_download_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in (5,26)],
        'independent_cpu_audit_minutes':[5,20],'gpu_validation_minutes':[10,28],
        'gpu_export_minutes':[0,1],'whole_branch_if_no_queues_minutes':[20,75],
        'GPU_download_seconds':0,'paid_cny':0,'cap_bytes':cap,
        'planning_assumptions':'Remaining4categories finish in one bounded window; reuse all existing HPC cache. Actual HPC network throughput unknown.',
        'automatic_GPU_condition':'All41categories399sequences3990frames complete; independent CPU replay passes;3GPUhour budget gate permits'}
    save(OUT/'forecast.json',forecast);print(json.dumps(forecast))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['submit','run']);a=p.parse_args()
    {'submit':submit,'run':execute}[a.mode]()
