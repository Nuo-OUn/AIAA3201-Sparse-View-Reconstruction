"""Prepare, then explicitly approve one continuous native 60k room run.

The short checkpoint is NOT resumed: native --ckpt does not restore optimizer,
scheduler, RNG or generated-loader state. All previous results are read-only.
"""
import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
GEO=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
OUT=GEO/'native_full_v1'
from geoquery_native_output_audit import read,save,sha


def source_defaults(source):
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Config')
    result={}
    for n in cls.body:
        if not isinstance(n,ast.AnnAssign) or not isinstance(n.target,ast.Name):continue
        if n.target.id=='max_steps':result['max_steps']=ast.literal_eval(n.value)
        if n.target.id in ('fix_steps','eval_steps','save_steps'):
            factory=next(x.value for x in n.value.keywords if x.arg=='default_factory')
            result[n.target.id]=ast.literal_eval(factory.body)
    if result['max_steps']!=60000 or result['eval_steps']!=[10000,20000,60000] or result['save_steps']!=[10000,20000,60000]:
        raise ValueError('Native defaults changed')
    if len(result['fix_steps'])!=30 or result['fix_steps'][-1]!=60000:
        raise ValueError('Native refinement schedule changed')
    return result


def full_command(criteria):
    command=list(criteria['native_command'])
    for flag in ('--max-steps','--save-steps','--eval-steps'):
        i=command.index(flag);del command[i:i+2]
    # Resolve from frozen native cwd rather than the Windows source mirror.
    remote_root=Path(criteria['native_cwd']).parent.parent.as_posix()
    destination=remote_root+'/runs/baseline_foundation_20261007/closure_20261008/geoquery_native/native_full_v1/execution/native_training'
    command[command.index('--result-dir')+1]=destination
    if '--ckpt' in command:raise ValueError('Incomplete-state resume is prohibited')
    return command


def plan():
    OUT.mkdir(exist_ok=False)
    criteria=read(GEO/'native_probe_v1/criteria.json')
    short=read(GEO/'native_short_acceptance_v1/receipt.json')
    source=GEO/'native_short_acceptance_v1/source_snapshot/examples_geoquery/gsplat/train_geoquery_gsplat.py'
    if short['status']!='NATIVE_SHORT_OUTPUT_PAIRING_REFERENCE_LOSS_CHECKPOINT_PASS':raise ValueError('Short validation incomplete')
    native_key='vendor/geoquery/examples_geoquery/gsplat/train_geoquery_gsplat.py'
    if sha(source)!=criteria['source_sha256'][native_key]:raise ValueError('Source snapshot mismatch')
    defaults=source_defaults(source.read_text(encoding='utf8'))
    document={'status':'READY_AWAITING_EXPLICIT_OVER30MIN_APPROVAL',
        'created_utc':datetime.now(timezone.utc).isoformat(),'official_commit':criteria['official_commit'],
        'scope':'Released native 60k room9 workflow with documented DA3 depth; not exact paper numerical reproduction.',
        'command':full_command(criteria),'native_cwd':criteria['native_cwd'],
        'criteria_sha256':sha(GEO/'native_probe_v1/criteria.json'),
        'short_acceptance_sha256':sha(GEO/'native_short_acceptance_v1/receipt.json'),
        'source_sha256':criteria['source_sha256'],'native_defaults':defaults,
        'expected_generated_frames':30*39,'generated_rounds_consumed_by_subsequent_training':29,
        'final_generation_after_last_evaluation':True,
        'data':{'scene':'room','training':short['train_names'],'test':short['test_names'],
            'rgb_grid':[779,519],'coordinates':'original COLMAP SfM units, camera-z reference depth',
            'reference_depth':'DA3-BASE conditioned only on the9training images and their SfM cameras',
            'official_protocol_extra_information':'All-source SfM geometry/cameras; test camera poses guide novel trajectory; native dimension discovery reads one test RGB.',
            'project_strict_protocol_equivalence':False},
        'from_scratch':True,'short_checkpoint_reused':False,'native_seed':42,
        'checkpoint_state_timing':'Saved before current optimizer update; evaluation after that update.',
        'resource':{'GPU':'1 A40','CPUs':4,'memory_GiB':64,'partition':'i64m1tga40u',
            'reason':'Native checkpoints omit complete recovery state; debug30minute split cannot preserve this native protocol.',
            'slurm_wall_seconds':3900,'workload_watchdog_seconds':3800,'native_process_timeout_seconds':3720,
            'paid_rate_cny_per_hour':0.58,'maximum_new_cost_cny':0.63,'download_bytes':0,
            'failure_action':'Preserve partial output; no automatic retry or checkpoint continuation.'},
        'timing':{'queue_wait':'UNKNOWN','duration_after_resources_minutes':[45,65],
            'model_load_minutes':[0.8,1.5],'optimization_minutes':[15,31],
            'generation_minutes':[28,31],'evaluation_export_minutes':[1,2],
            'measured_short_generation_seconds':short['generation_wall_seconds_rounded'],
            'scaled_generation_seconds':short['generation_wall_seconds_rounded']*30,
            'basis':'39-view end-to-end refinement56s; native3100prefix117.61s includes56srefinement and14sevaluation. Later Gaussian growth is unmeasured; ranges are planning assumptions.',
            'hard_limit_is_not_completion_guarantee':True},
        'budget_snapshot':{'actual_validation_gpu_seconds':4949,'future_VGGT_reservation_seconds':1800,
            'new_full_reservation_seconds':3900,'total_reserved_seconds':10649,'limit_seconds':10800,
            'paid_committed_cny':1.82,'paid_cap_cny':10,'must_reconcile_before_submission':True},
        'predeclared_acceptance':{'native_exit_code':0,'loop_iterations':60000,
            'checkpoint_indices':[9999,19999,59999],'all_saved_parameters':'finite',
            'refinement_rounds':30,'frames_per_round':39,'missing_depth_fallbacks':0,
            'metric_names':['PSNR_float','SSIM_torchmetrics_float','LPIPS_Alex_normalizeTrue_float'],
            'per_frame_RGB_binding':'independent CPU check after execution',
            'paper_numeric_tolerance':None,'numerical_target_missing_is_not_FAIL':True},
        'remaining_claim_limits':['No author room-only number','Author parent GS checkpoint unavailable',
            'DA3 is a documented alternative, not paper MVSFormer++','Compatible dependency overlay is not a recovered exact author environment',
            'Raw native stochastic real/generated sampling counts are not individually instrumented']}
    save(OUT/'execution_plan.json',document)
    print(json.dumps({'status':document['status'],'plan_sha256':sha(OUT/'execution_plan.json'),
                      'budget':document['budget_snapshot'],'timing':document['timing']}))


def check_approval(approval,plan_hash):
    if (approval.get('status')!='APPROVED' or approval.get('execution_plan_sha256')!=plan_hash
        or approval.get('single_job_over_30_minutes') is not True
        or approval.get('maximum_GPU_seconds')!=3900 or approval.get('maximum_new_cost_cny')!=0.63):
        raise PermissionError('Explicit approval of the exact65minute0.63CNYplan is required')


def prepare():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation required')
    document=read(OUT/'execution_plan.json');criteria=read(GEO/'native_probe_v1/criteria.json')
    source=ROOT/'vendor/geoquery/examples_geoquery/gsplat/train_geoquery_gsplat.py'
    if source_defaults(source.read_text())!=document['native_defaults']:raise ValueError('Defaults changed')
    records=[]
    for row in criteria['weights']:
        p=ROOT/row['path']
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Weight changed')
        records.append({'path':row['path'],'sha256':row['sha256'],'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns})
    for rel,digest in document['source_sha256'].items():
        if sha(ROOT/rel)!=digest:raise ValueError('Native source changed')
    for row in criteria['training_frames']:
        if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Training image changed')
    depth=read(GEO/'native_probe_v1/depth_prediction/receipt.json')
    for row in depth['frames']:
        if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Reference depth changed')
    save(OUT/'cpu_readiness.json',{'status':'READY_WITHOUT_GPU_SUBMISSION','job_id':os.environ['SLURM_JOB_ID'],
        'execution_plan_sha256':sha(OUT/'execution_plan.json'),'weights':records,
        'depth_receipt_sha256':sha(GEO/'native_probe_v1/depth_prediction/receipt.json'),
        'source_sha256':document['source_sha256']})
    print('READY_WITHOUT_GPU_SUBMISSION')


def native():
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Allocation required')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Allocated CUDA required')
    document=read(OUT/'execution_plan.json');ph=sha(OUT/'execution_plan.json')
    check_approval(read(OUT/'approval.json'),ph)
    prepared=read(OUT/'cpu_readiness.json')
    if prepared['status']!='READY_WITHOUT_GPU_SUBMISSION' or prepared['execution_plan_sha256']!=ph:
        raise ValueError('CPU readiness binding changed')
    for row in prepared['weights']:
        st=(ROOT/row['path']).stat()
        if (st.st_size,st.st_mtime_ns)!=(row['bytes'],row['mtime_ns']):raise ValueError('Weight changed after CPU hash verification')
    for rel,digest in document['source_sha256'].items():
        if sha(ROOT/rel)!=digest:raise ValueError('Native source changed')
    out=OUT/'execution';out.mkdir(exist_ok=False)
    result={'status':'INCOMPLETE_NATIVE_FULL','job_id':os.environ['SLURM_JOB_ID'],'execution_plan_sha256':ph,
            'command':document['command'],'paper_numerical_reproduction':'UNVERIFIED'}
    start=time.monotonic()
    try:
        with (out/'native.log').open('x') as log:
            child=subprocess.run(document['command'],cwd=document['native_cwd'],stdout=log,stderr=subprocess.STDOUT,
                timeout=document['resource']['native_process_timeout_seconds'])
        result['returncode']=child.returncode
        if child.returncode:raise RuntimeError('Native full execution failed')
        d=out/'native_training';benchmark=(d/'benchmark_results.txt').read_text()
        if 'Max steps: 60000' not in benchmark or 'Total forward calls: 1170' not in benchmark:raise ValueError('Incomplete native schedule')
        if 'Warning: No reference depth' in (out/'native.log').read_text():raise ValueError('Depth fallback occurred')
        exact={f'{i:04d}.png' for i in range(39)}
        for step in document['native_defaults']['fix_steps']:
            if {p.name for p in (d/f'renders/novel/{step-1}/Fixed').iterdir()}!=exact:raise ValueError('Incomplete generation round')
        checkpoints=[]
        for index in document['predeclared_acceptance']['checkpoint_indices']:
            p=d/f'ckpts/ckpt_{index}_rank0.pt';state=torch.load(p,map_location='cpu',weights_only=True)
            if state['step']!=index or not all(torch.isfinite(v).all().item() for v in state['splats'].values()):raise ValueError('Invalid saved state')
            checkpoints.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p),'step_index':index,'gaussians':len(state['splats']['means'])})
        result.update(status='NATIVE_60K_EXECUTION_PASS_CPU_OUTPUT_AUDIT_PENDING',benchmark_text=benchmark,checkpoints=checkpoints,
            remaining_claim_limits=document['remaining_claim_limits'])
    except Exception as exc:
        result['error']=type(exc).__name__+': '+str(exc)
        raise
    finally:
        result['wall_seconds']=time.monotonic()-start;save(out/'result.json',result)
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','prepare','native']);a=p.parse_args()
    {'plan':plan,'prepare':prepare,'native':native}[a.mode]()
