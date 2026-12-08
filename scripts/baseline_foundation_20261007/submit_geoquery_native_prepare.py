"""Submit one free CPU import/install/native-parser check, never GPU training."""
from datetime import datetime,timedelta,timezone
import json,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
from submit_job import query
from co3d_cpu_followthrough import claim_submission,read,save
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native/transport_recovery_v1'


def main():
    local=read(OUT/'local_receipt.json')
    if local['status']!='LOCAL_CPU_COMPLETE_READY_HPC_IMPORT':raise ValueError('Complete transport required')
    snapshot={'jobs':query(['squeue','-u','hyan904','-o','%.16i %.12P %.35j %.10T %.30R']),
       'qos':query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU'])}
    save(OUT/'prepare_submission_preflight.json',snapshot)
    stage='bf_geo_native_prepare_cpu'
    receipt=claim_submission(stage,read(ROOT/'logs/budget_ledger.json'),OUT)
    command=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
       '--cpu-only','--cpus','4','--mem','24G','--time','00:25:00','--',
       'bash','scripts/baseline_foundation_20261007/geoquery_native_prepare.sh']
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    with receipt.open('x') as f:f.write(result.stdout)
    if result.returncode:raise RuntimeError('No automatic resubmission: '+result.stderr+result.stdout)
    job=json.loads(result.stdout);now=datetime.now(timezone(timedelta(hours=8)))
    estimate={'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'queue_wait':'UNKNOWN',
       'cpu_import_minutes':[1,3],'offline_install_compile_minutes':[5,12],
       'native_cli_and_parser_minutes':[1,3],'export_minutes':[1,2],
       'hard_wall_minutes':25,'gpu_seconds':0,'paid_cny':0,
       'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in (8,20)],
       'remaining_stage':'Reference depth and bounded native GPU throughput are not started by this CPU preparation.'}
    save(OUT/'prepare_submission_estimate.json',estimate);print(json.dumps(estimate))


if __name__=='__main__':main()
