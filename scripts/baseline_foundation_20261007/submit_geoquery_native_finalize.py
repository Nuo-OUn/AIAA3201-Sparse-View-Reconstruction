"""Bounded CPU recovery and depth-contract checks; no install/download/GPU."""
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
from submit_job import query
from co3d_cpu_followthrough import claim_submission,read,save


def main():
    out=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native/verification_repair_v1'
    previous=read(out.parent/'installation_v1/receipt.json')
    if previous['status']!='FAILED_NO_AUTOMATIC_RETRY' or previous['job_id']!='12944380':
        raise ValueError('Only the documented CPU validation failure is handled')
    save(out/'submission_preflight.json',{'jobs':query(['squeue','-u','hyan904','-o','%.16i %.12P %.35j %.10T %.30R']),
        'qos':query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU'])})
    stage='bf_geo_native_finalize_cpu'
    receipt=claim_submission(stage,read(ROOT/'logs/budget_ledger.json'),out)
    command=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
        '--cpu-only','--cpus','2','--mem','8G','--time','00:08:00','--',
        'bash','scripts/baseline_foundation_20261007/geoquery_native_finalize.sh']
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    with receipt.open('x') as f:f.write(result.stdout)
    if result.returncode:raise RuntimeError('No automatic resubmit: '+result.stdout+result.stderr)
    job=json.loads(result.stdout);now=datetime.now(timezone(timedelta(hours=8)))
    estimate={'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
        'native_cli_parser_minutes':[0.5,2],'depth_index_normalization_minutes':[0.5,1.5],
        'export_minutes':[0.2,0.5],'duration_after_resources_minutes':[1,4],
        'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in (1,4)],
        'hard_wall_minutes':8,'GPU_seconds':0,'paid_cny':0,'downloads':False,
        'remaining_stage':'Actual reference-depth inference and native training not launched.'}
    save(out/'submission_estimate.json',estimate);print(json.dumps(estimate))


if __name__=='__main__':main()
