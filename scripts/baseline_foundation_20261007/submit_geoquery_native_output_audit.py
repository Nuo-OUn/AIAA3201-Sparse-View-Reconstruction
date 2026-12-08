"""A single bounded, no-download CPU audit; no GPU follow-on submission."""
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from submit_job import query
from co3d_cpu_followthrough import claim_submission,read,save


def main():
    out=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native/native_short_audit_job_v1'
    out.mkdir(exist_ok=False)
    save(out/'preflight.json',{'jobs':query(['squeue','-u','hyan904','-o','%i %j %T %R']),
        'qos':query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU'])})
    stage='bf_geo_native_output_cpu'
    receipt=claim_submission(stage,read(ROOT/'logs/budget_ledger.json'),out)
    command=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
        '--cpu-only','--cpus','2','--mem','12G','--time','00:05:00','--',
        'bash','scripts/baseline_foundation_20261007/geoquery_native_output_audit.sh']
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    with receipt.open('x') as f:f.write(result.stdout)
    if result.returncode:raise RuntimeError('No automatic retry: '+result.stderr+result.stdout)
    job=json.loads(result.stdout);now=datetime.now(timezone(timedelta(hours=8)))
    forecast={'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
        'computation_minutes':[0.5,2],'export_minutes':[0.1,0.5],'duration_after_resources_minutes':[1,3],
        'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in (1,3)],
        'GPU_seconds':0,'paid_cny':0,'no_downloads':True,'automatic_retry':False}
    save(out/'forecast.json',forecast);print(json.dumps(forecast))


if __name__=='__main__':main()
