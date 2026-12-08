"""Manually recover one conclusively unstarted expired queue request.

Reuse the user's approved native65minute recipe and unused output destination.
Keep the old failed scheduling record; do not retry an executed/ambiguous run.
"""
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from submit_job import query
from co3d_cpu_followthrough import claim_submission,read,save,TERMINAL,PENDING
from geoquery_native_full import check_approval,sha


def require_unstarted(row,allocation,output_exists):
    if (str(row.get('job_id'))!='12946476' or row.get('stage')!='bf_geo_native_full60k'
        or row.get('status')!='DEADLINE' or row.get('elapsed_seconds')!=0
        or float(row.get('cost_actual_cny','nan'))!=0 or output_exists):
        raise ValueError('Old request must be settled, unstarted, zero-cost and without outputs')
    if (allocation['JobID']!='12946476' or allocation['User']!='hyan904'
        or allocation['JobName']!='p4_bf_geo_native_full60k' or allocation['State']!='DEADLINE'
        or allocation['ElapsedRaw']!='0' or allocation['Start']!='None' or allocation['AllocTRES']!=''):
        raise ValueError('Independent scheduler evidence does not prove zero execution')


def accounted_budget(ledger,known):
    rows=ledger['jobs'];ids=[str(r['job_id']) for r in rows if r.get('job_id') is not None]
    if len(ids)!=len(set(ids)) or not set(map(str,known))<=set(ids):raise ValueError('Ledger identity incomplete')
    used,reserved=83,0;included=[]
    for r in rows:
        if type(r.get('cpu_only')) is not bool:raise ValueError('Unknown CPU/GPU scope')
        if r['cpu_only']:continue
        status=r.get('status')
        if status not in TERMINAL|PENDING:raise ValueError('Unknown GPU outcome')
        if str(r.get('job_id')) not in set(map(str,known)) and not r.get('stage','').startswith('bf_'):continue
        settled=status in TERMINAL and r.get('cost_actual_cny') is not None
        sec=r.get('elapsed_seconds') if settled else r.get('walltime_seconds')
        if type(sec) is not int or sec<0 or (not settled and sec==0):raise ValueError('Missing allocation time')
        if settled:used+=sec
        else:reserved+=sec
        included.append({'job_id':r['job_id'],'seconds':sec,'actual':settled})
    # Full VGGT has finished. There is no future1800second reservation to add.
    total=used+reserved+3900
    if total>10800:raise PermissionError('Approved3GPUhourcap exceeded')
    return {'actual_gpu_seconds':used,'active_reserved_gpu_seconds':reserved,
        'completed_VGGT_future_reservation_seconds':0,'new_native_reservation_seconds':3900,
        'total_seconds':total,'limit_seconds':10800,'included_jobs':included}


def main():
    base=ROOT/'runs/baseline_foundation_20261007'
    full=base/'closure_20261008/geoquery_native/native_full_v1'
    out=base/'closure_20261009/geoquery_queue_recovery_v1'
    plan=read(full/'execution_plan.json');check_approval(read(full/'approval.json'),sha(full/'execution_plan.json'))
    subprocess.run([str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--reconcile'],cwd=ROOT,check=True,capture_output=True)
    ledger=read(ROOT/'logs/budget_ledger.json');old=next(r for r in ledger['jobs'] if str(r.get('job_id'))=='12946476')
    fields=['JobID','User','JobName','State','ElapsedRaw','Start','AllocTRES']
    output=query(['sacct','-X','-n','-P','-j','12946476','--format='+','.join(fields)])
    rows=[line.split('|') for line in output.splitlines() if line.startswith('12946476|')]
    if len(rows)!=1:raise ValueError('Ambiguous previous allocation')
    allocation=dict(zip(fields,rows[0]));require_unstarted(old,allocation,(full/'execution').exists())
    vggt=base/'official_vggt_co3d_full_native/v2/gpu'
    vrow=next(r for r in ledger['jobs'] if str(r.get('job_id'))=='12947045')
    if vrow['status']!='COMPLETED' or read(vggt/'summary.json')['status']!='PASS' or read(vggt/'execution.json')['returncode']!=0:
        raise ValueError('Completed VGGT must justify releasing its future reservation')
    known=read(base/'jobs/omega_contrast_completed/accounting_preservation.json')
    gate=accounted_budget(ledger,[r['job_id'] for r in known['jobs']])
    ready=read(full/'cpu_readiness.json')
    if ready['execution_plan_sha256']!=sha(full/'execution_plan.json'):raise ValueError('Readiness binding changed')
    for r in ready['weights']:
        s=(ROOT/r['path']).stat()
        if (s.st_size,s.st_mtime_ns)!=(r['bytes'],r['mtime_ns']):raise ValueError('Weight changed since CPU hash verification')
    for path,digest in plan['source_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Native source changed')
    probe=full.parent/'native_probe_v1'
    for row in read(probe/'criteria.json')['training_frames']+read(probe/'depth_prediction/receipt.json')['frames']:
        if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Prepared input changed')
    out.mkdir(exist_ok=False)
    save(out/'preflight.json',{'previous_allocation':allocation,'previous_settled_ledger':old,'budget':gate,
        'approved_plan_sha256':sha(full/'execution_plan.json'),'approval_sha256':sha(full/'approval.json'),
        'changes':'Queue allowance6to24hours only; same approved execution, price ceiling and unused output. No automatic retry.',
        'jobs':query(['squeue','-u','hyan904','-o','%i %P %j %T %R']),
        'quota':query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU'])})
    stage='bf_geo_native_full60k_queue2';receipt=claim_submission(stage,ledger,out)
    command=[str(ROOT/'envs/part1/bin/python'),'-B','scripts/submit_job.py','--stage',stage,
        '--paid','--cpus','4','--mem','64G','--time','01:05:00','--queue-wait-minutes','1440','--',
        'timeout','--signal=TERM','--kill-after=15s','3800s','bash','scripts/baseline_foundation_20261007/geoquery_native_full.sh','native']
    env=os.environ.copy();env.pop('CUDA_VISIBLE_DEVICES',None)
    child=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True)
    with receipt.open('x') as f:f.write(child.stdout)
    if child.returncode:raise RuntimeError('No automatic retry: '+child.stdout+child.stderr)
    job=json.loads(child.stdout);now=datetime.now(timezone(timedelta(hours=8)))
    forecast={'job_id':job['job_id'],'submitted_beijing':now.isoformat(),'previous_job':'12946476',
        'queue_wait':'UNKNOWN','queue_allowance_hours':24,'queue_allowance_is_not_start_prediction':True,
        'compute_minutes':[44,63],'evaluation_export_minutes':[1,2],'duration_after_resources_minutes':[45,65],
        'if_immediate_resources_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in (45,65)],
        'max_new_cost_cny':0.63,'hard_wall_minutes':65,'budget':gate,'automatic_retry':False}
    save(out/'forecast.json',forecast);print(json.dumps(forecast))


if __name__=='__main__':main()
