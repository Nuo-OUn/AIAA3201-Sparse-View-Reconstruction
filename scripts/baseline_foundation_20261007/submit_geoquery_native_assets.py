"""Submit only the approved native-asset CPU download, at most once."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
sys.path.insert(0,str(ROOT/'scripts'))
from co3d_cpu_followthrough import claim_submission, read, save
from geoquery_native_assets import OUT, validate_approval
from submit_job import query


def main():
    validate_approval(read(OUT/'native_assets_download_approval.json'),OUT/'native_assets_download_plan.json')
    preflight={}
    for key,command in {
        'current_jobs':['squeue','-u','hyan904','-o','%.18i %.16P %.35j %.10T %.10M %.10l %.30R'],
        'quotas':['sacctmgr','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU','-P'],
        'filesystem':['df','-B1',str(ROOT/'.cache'),str(ROOT/'data')],
    }.items():
        preflight[key]=query(command)
    save(OUT/'native_assets_submission_preflight.json',preflight)
    stage='bf_geo_native_assets_cpu'
    receipt=claim_submission(stage,read(ROOT/'logs/budget_ledger.json'),OUT)
    cmd=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
         '--cpu-only','--cpus','2','--mem','8G','--time','00:25:00','--',
         'bash','scripts/run_python.sh','-B','scripts/baseline_foundation_20261007/geoquery_native_assets.py','--mode','download']
    result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    with receipt.open('x',encoding='utf8') as stream:stream.write(result.stdout)
    if result.returncode:
        raise RuntimeError('No automatic retry after submission failure: '+result.stderr+result.stdout)
    job=json.loads(result.stdout)
    now=datetime.now(timezone(timedelta(hours=8)))
    estimate={'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
              'cpu_download_and_validation_minutes':[5,20],'export_minutes':[1,2],
              'hard_wall_minutes':25,'gpu_seconds':0,'paid_cny':0,
              'if_resources_immediate_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in (6,22)],
              'remaining_stage':'CPU installation/build and native depth/throughput checks follow data validation; no GPU training submitted by this downloader.'}
    save(OUT/'native_assets_submission_estimate.json',estimate)
    print(json.dumps(estimate))


if __name__=='__main__':main()
