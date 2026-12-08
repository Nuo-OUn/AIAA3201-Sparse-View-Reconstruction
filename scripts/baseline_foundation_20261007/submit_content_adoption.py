"""One bounded CPU audit submission with immutable claim and Beijing estimate."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/content_split'
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
from co3d_cpu_followthrough import claim_submission,read,save


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    stage='bf_content_adopt_cpu'
    receipt=claim_submission(stage,read(ROOT/'logs/budget_ledger.json'),OUT)
    command=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
        '--cpu-only','--cpus','2','--mem','8G','--time','00:05:00','--',
        'bash','scripts/run_python.sh','-B','scripts/baseline_foundation_20261007/adopt_content_disjoint_results.py']
    result=subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
    with receipt.open('x',encoding='utf8') as f:f.write(result.stdout)
    if result.returncode:
        raise RuntimeError('Submission failed, no retry: '+result.stderr+result.stdout)
    data=json.loads(result.stdout)
    now=datetime.now(timezone(timedelta(hours=8)))
    forecast={'job_id':data['job_id'],'submitted_beijing':now.isoformat(),'queue':'UNKNOWN',
              'cpu_compute_and_export_minutes':[1,3],'hard_wall_minutes':5,'gpu_seconds':0,'cost_cny':0,
              'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=n)).isoformat() for n in (1,3)],
              'remaining_project':'Unchanged; official GPU/download gates separate'}
    save(OUT/'adoption_forecast.json',forecast)
    print(json.dumps(forecast))


if __name__=='__main__':main()
