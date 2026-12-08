"""One reviewed missing-PATH repair; reuse prior depth and preserve failed probe."""
import argparse
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
from submit_job import query
from co3d_cpu_followthrough import read,save,claim_submission,budget


def main(mode):
    base=ROOT/'runs/baseline_foundation_20261007'
    out=base/'closure_20261008/geoquery_native/native_probe_path_repair_v2'
    out.mkdir(exist_ok=True)
    cpu=mode=='cpu'
    failure=read(out.parent/'native_probe_v1/native_result.json')
    if failure['job_id']!='12945330' or failure['status']!='NATIVE_SHORT_FAILED':raise ValueError('Wrong failure scope')
    save(out/(mode+'_preflight.json'),{'jobs':query(['squeue','-u','hyan904','-o','%.16i %.12P %.35j %.10T %.30R']),
        'qos':query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU'])})
    if not cpu:
        if read(out/'cpu_path_check.json')['status']!='PASS':raise ValueError('PATH repair needs CPU validation')
        probe=out.parent/'native_probe_v1'
        if read(probe/'criteria.json')['status']!='CPU_NATIVE_INPUTS_FROZEN' or read(probe/'depth_criteria.json')['status']!='CPU_DEPTH_INPUTS_FROZEN':
            raise ValueError('CPU readiness missing')
        if read(base/'official_gs_room/full_approval.json')['total_validation_budget_gpu_seconds']!=10800:raise PermissionError('3happroval required')
        subprocess.run([str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--reconcile'],cwd=ROOT,check=True,capture_output=True)
        known=read(base/'jobs/omega_contrast_completed/accounting_preservation.json')
        gate=budget(read(ROOT/'logs/budget_ledger.json'),[r['job_id'] for r in known['jobs']])
        # Keep the previously reserved future full VGGT allocation, too.
        total=gate['actual_gpu_seconds']+gate['pending_reserved_gpu_seconds']+gate['new_gpu_reservation_seconds']+600
        gate.update(geoquery_probe_reserved_seconds=600,total_with_future_vggt_and_geoquery=total)
        if total>10800:raise PermissionError('Existing3hcap exceeded')
        save(out/'budget_gate.json',gate)
    stage='bf_geo_native_path_'+mode
    receipt=claim_submission(stage,read(ROOT/'logs/budget_ledger.json'),out)
    command=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
        '--cpus','2' if cpu else '4','--mem','16G' if cpu else '48G',
        '--time','00:05:00' if cpu else '00:10:00']
    if cpu:command.append('--cpu-only')
    script='geoquery_native_path_retry.sh'
    environment=os.environ.copy()
    if not cpu:environment.pop('CUDA_VISIBLE_DEVICES',None)
    workload=['bash','scripts/baseline_foundation_20261007/'+script,mode]
    if not cpu:workload=['timeout','--signal=TERM','--kill-after=15s','540s']+workload
    result=subprocess.run(command+['--']+workload,cwd=ROOT,
        env=environment,capture_output=True,text=True)
    with receipt.open('x') as f:f.write(result.stdout)
    if result.returncode:raise RuntimeError('Submission rejected; no retry: '+result.stderr+result.stdout)
    job=json.loads(result.stdout);now=datetime.now(timezone(timedelta(hours=8)))
    minutes=(1,4) if cpu else (2,8)
    forecast={'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
        'preparation_or_depth_minutes':[0.5,2] if cpu else [0.1,1],
        'native_compute_minutes':[0,0] if cpu else [1.5,6],
        'evaluation_export_minutes':[0.2,1] if cpu else [0.4,1],
        'duration_after_resources_minutes':list(minutes),'hard_wall_minutes':5 if cpu else 10,
        'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in minutes],
        'GPU_seconds_reserved':0 if cpu else 600,'paid_cny':0,'automatic_retry':False,
        'claim':'Bounded native interface/throughput test, not full60000step reproduction.'}
    save(out/(mode+'_forecast.json'),forecast);print(json.dumps(forecast))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu','gpu']);a=p.parse_args();main(a.mode)
