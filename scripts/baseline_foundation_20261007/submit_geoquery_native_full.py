"""CPU readiness can run now; native full GPU submission requires exact approval."""
import argparse
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from submit_job import query
from co3d_cpu_followthrough import claim_submission,budget,read,save
from geoquery_native_full import check_approval,sha


def combined_budget(gate,full_seconds):
    total=gate['actual_gpu_seconds']+gate['pending_reserved_gpu_seconds']+gate['new_gpu_reservation_seconds']+full_seconds
    if full_seconds!=3900 or total>gate['limit_seconds']:
        raise PermissionError('Native full run plus reserved VGGT exceeds approved3GPUhours')
    return {**gate,'full_native_reserved_seconds':full_seconds,'total_with_VGGT_and_native':total}


def main(mode):
    base=ROOT/'runs/baseline_foundation_20261007'
    out=base/'closure_20261008/geoquery_native/native_full_v1'
    plan=read(out/'execution_plan.json');cpu=mode=='cpu'
    if not cpu:
        check_approval(read(out/'approval.json'),sha(out/'execution_plan.json'))
        readiness=read(out/'cpu_readiness.json')
        if readiness['status']!='READY_WITHOUT_GPU_SUBMISSION' or readiness['execution_plan_sha256']!=sha(out/'execution_plan.json'):
            raise ValueError('Exact CPU readiness is required')
        subprocess.run([str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--reconcile'],cwd=ROOT,check=True,capture_output=True)
        known=read(base/'jobs/omega_contrast_completed/accounting_preservation.json')
        gate=budget(read(ROOT/'logs/budget_ledger.json'),[r['job_id'] for r in known['jobs']])
        save(out/'budget_gate.json',combined_budget(gate,plan['resource']['slurm_wall_seconds']))
    save(out/(mode+'_preflight.json'),{'jobs':query(['squeue','-u','hyan904','-o','%i %P %j %T %R']),
        'qos':query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
        'A40_partitions':query(['sinfo','-h','-p','debug,i64m1tga40u','-N','-o','%N|%T|%G'])})
    stage='bf_geo_native_full_prepare' if cpu else 'bf_geo_native_full60k'
    receipt=claim_submission(stage,read(ROOT/'logs/budget_ledger.json'),out)
    command=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
        '--cpus','2' if cpu else '4','--mem','8G' if cpu else '64G','--time','00:05:00' if cpu else '01:05:00',
        '--cpu-only' if cpu else '--paid']
    workload=['bash','scripts/baseline_foundation_20261007/geoquery_native_full.sh','prepare' if cpu else 'native']
    if not cpu:workload=['timeout','--signal=TERM','--kill-after=15s','3800s']+workload
    env=os.environ.copy()
    if not cpu:env.pop('CUDA_VISIBLE_DEVICES',None)
    result=subprocess.run(command+['--']+workload,cwd=ROOT,env=env,capture_output=True,text=True)
    with receipt.open('x') as f:f.write(result.stdout)
    if result.returncode:raise RuntimeError('No automatic retry: '+result.stderr+result.stdout)
    job=json.loads(result.stdout);now=datetime.now(timezone(timedelta(hours=8)))
    durations=[1,4] if cpu else plan['timing']['duration_after_resources_minutes']
    forecast={'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
        'computation_minutes':[0.5,3] if cpu else [44,63],'evaluation_export_minutes':[0.1,1] if cpu else [1,2],
        'duration_after_resources_minutes':durations,
        'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in durations],
        'hard_wall_minutes':5 if cpu else 65,'GPU_seconds_reserved':0 if cpu else 3900,
        'maximum_new_cost_cny':0 if cpu else 0.63,'automatic_retry':False,
        'remaining_scope':'GPU awaits approval; CPU readiness does not trigger GPU submission' if cpu else 'Independent CPU output audit after full run; paper equivalence remains scoped'}
    save(out/(mode+'_forecast.json'),forecast);print(json.dumps(forecast))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu','gpu']);a=p.parse_args();main(a.mode)
