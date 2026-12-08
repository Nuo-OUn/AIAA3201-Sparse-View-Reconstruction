"""Plan an approval-gated selective Part3 repair; never submits or merges.

Infrastructure recovery v2: at most 14 minutes per scene, with a 60-second exit margin.
The original frozen plan, scientific inputs and output namespace are unchanged.
Only scheduler lookup and the allocation-relative deadline differ from v1. Old R0 and
C0 stay intact. New dataset caches/results remain in a separate namespace.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
PLAN_DIR=ROOT/'runs/baseline_foundation_20261007/selective_rerun'
NEW_ROOT='runs/part3_baseline_v1_candidate'
SCENES=('Waymo-405841','DL3DV-2','Re10k-1')
MAP='runs/baseline_foundation_20261007/fusion/integration_mapping.json'
TEMPLATE='configs/core_continuation_pipeline.json'
SHARED='runs/baseline_foundation_20261007/fusion/shared_r1_v1'


def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def flag(argv,key):
    return argv[argv.index(key)+1] if key in argv else None


def setflag(argv,key,value):
    argv=list(argv)
    if key in argv:argv[argv.index(key)+1]=value
    else:argv += [key,value]
    return argv


def bind(files,path):
    p=ROOT/path
    if not p.is_file():raise FileNotFoundError(path)
    files[path]={'sha256':sha(p),'bytes':p.stat().st_size}


def plan():
    pipeline=load(ROOT/TEMPLATE);mapping=load(ROOT/MAP);cfg=load(ROOT/'configs/part3.json')
    files={};actions=[];scenes=[]
    for path in [TEMPLATE,MAP,'configs/part3.json',SHARED+'/summary.json',SHARED+'/criteria.json',
                 'scripts/baseline_foundation_20261007/fusion_integration.patch',str(Path(__file__).relative_to(ROOT))]:bind(files,path)
    for path in ['p4/part3/__init__.py','p4/part3/views.py','p4/train.py','p4/geometry.py','p4/evaluate.py','p4/common.py',
                 'scripts/runtime.sh','scripts/run_python.sh','scripts/part3_python.sh','weights/geoquery/verified.json']:
        bind(files,path)
    if load(ROOT/SHARED/'summary.json')['status']!='PASS':raise ValueError('Shared R1 candidate incomplete')
    for scene in SCENES:
        original=f'runs/part3/{scene}/seed2026';new=f'{NEW_ROOT}/{scene}/seed2026';dataset=f'runs/part2/{scene}/sparse/dataset'
        parent=original+'/R0/checkpoints/latest.pth';bind(files,parent);bind(files,original+'/R0/training_status.json')
        status=load(ROOT/(original+'/R0/training_status.json'))
        if status['status']!='complete' or status['iteration']!=7000 or status['checkpoint_sha256']!=files[parent]['sha256']:raise ValueError('Invalid old R0')
        for p in ['manifest.json','sparse/0/images.txt','sparse/0/cameras.txt','sparse/0/points3D.txt']:bind(files,dataset+'/'+p)
        for frame in load(ROOT/dataset/'manifest.json')['frames']:
            path=dataset+'/images/'+frame['name'];bind(files,path)
            if files[path]['sha256']!=frame['sha256']:raise ValueError('Training RGB differs from manifest')
        for p in ['manifest.json','eval_reference.json']:bind(files,f'data/prepared/{scene}/'+p)
        for frame in load(ROOT/f'data/prepared/{scene}/manifest.json')['frames']:
            if frame['split']=='test':
                path=f'data/prepared/{scene}/'+frame['processed_path'];bind(files,path)
                if files[path]['sha256']!=frame['processed_sha256']:raise ValueError('Evaluation RGB differs from manifest')
        selected=[]
        order=[('C1',1,'fit'),('C1',1,'eval'),('C2',1,'fit'),('C2',1,'eval')]+[(b,2,a) for b in ('C1','C2') for a in ('render','gen','fit','eval')]
        for branch in ('C1','C2'):
            generation=f'{SHARED}/{scene}/{branch}/generation';bind(files,generation+'/generated.json')
            g=load(ROOT/(generation+'/generated.json'))
            if g['inputs']['parent_checkpoint_sha256']!=files[parent]['sha256'] or g['inputs']['config_hash']!=canonical(cfg):raise ValueError('Shared generation mismatch')
            for p,h in g['files'].items():
                bind(files,generation+'/'+p)
                if files[generation+'/'+p]['sha256']!=h:raise ValueError('Changed shared observation')
        for branch,round_number,kind in order:
            oldstage=original+f'/{branch}/R{round_number}'
            hits=[]
            for entry in pipeline['stages']:
                argv=entry.get('command',[])
                expected=oldstage+({'render':'/rendering','gen':'/generation'}.get(kind,''))
                if kind=='eval':matched=flag(argv,'--model')==oldstage and flag(argv,'--split')=='test'
                else:matched=flag(argv,'--output')==expected and len(argv)>2 and argv[2]=={'fit':'train','render':'render','gen':'generate'}[kind]
                if matched:hits.append(entry)
            if len(hits)!=1:raise ValueError(f'Expected one exact pipeline template: {scene}/{branch}/{round_number}/{kind}, found {len(hits)}')
            source=hits[0];argv=[]
            for value in source['command']:
                if value==dataset:value=new+'/_dataset'
                elif value.startswith(original+'/') and not value.startswith(original+'/R0/'):
                    value=new+value[len(original):]
                argv.append(value)
            if '--max-seconds' in argv:argv=setflag(argv,'--max-seconds','660')
            if kind=='fit' and round_number==1:
                argv=setflag(argv,'--generated',f'{SHARED}/{scene}/{branch}/generation')
                argv.append('--allow-legacy-parent')
            if kind=='eval' and (argv[:4]!=['bash','scripts/run_python.sh','-m','p4.evaluate'] or flag(argv,'--iteration')!=str(7000+3000*round_number)):
                raise ValueError('Unexpected evaluation CLI template')
            outputs=[]
            for output in source['outputs']:
                if not output['path'].startswith(original+'/'):raise ValueError('Template output outside original scene')
                output=dict(output);output['path']=new+output['path'][len(original):];outputs.append(output)
            for required in source.get('requires',[]):
                bind(files,required['path'])
                if 'field' in required and load(ROOT/required['path']).get(required['field'])!=required['value']:
                    raise ValueError('Template prerequisite incomplete: '+required['path'])
            action_id=f'{scene}/{branch}/R{round_number}/{kind}'
            dependency=[]
            if kind=='eval':dependency=[f'{scene}/{branch}/R{round_number}/fit']
            elif kind=='render':dependency=[f'{scene}/{branch}/R1/fit']
            elif kind=='gen':dependency=[f'{scene}/{branch}/R2/render']
            elif round_number==2:dependency=[f'{scene}/{branch}/R2/gen']
            entry={'id':action_id,'scene':scene,'branch':branch,'round':round_number,'kind':kind,'argv':argv,'outputs':outputs,
                   'logical_dependencies':dependency,'sequential_predecessor':selected[-1] if selected else None,
                   'template_stage':source['name'],'template_argv':source['command']}
            actions.append(entry);selected.append(action_id)
        scenes.append({'scene':scene,'output':new,'old_R0':parent,'old_C0_preserved':original+'/C0',
                       'dataset_clone':{'source':dataset,'target':new+'/_dataset','method':'copy sparse geometry+manifest; read-only reference to original train RGB directory; native PLY cache writes confined to clone'},
                       'actions':selected,'hard_slurm_wall_seconds':900,'runner_deadline_seconds':840,'max_job_attempts':1,
                       'planned_argv':['bash','scripts/run_python.sh','-B',str(Path(__file__).relative_to(ROOT)),'--mode','run','--scene',scene,'--approval','APPROVED_RECEIPT_PATH_REQUIRED']})
    expected={'p4/part3/trainer.py':mapping['integration_result_sha256_if_applied'],'p4/part3/__main__.py':mapping['cli_result_sha256_if_applied']}
    document={'schema_version':1,'status':'PLANNED_NOT_APPROVED_NOT_SUBMITTED','output_root':NEW_ROOT,'immutable_config':{'path':'configs/part3.json','file_sha256':files['configs/part3.json']['sha256'],'canonical_digest':canonical(cfg)},
              'required_integrated_source_sha256':expected,'inputs':files,'scenes':scenes,'actions':actions,
              'counts':{'jobs':3,'training':12,'test_evaluation':12,'render':6,'generation':6,'actions':36},
              'runtime_plan':{'queue_wait':'unknown','estimated_gpu_minutes_total':[20,30],'basis':'Previously measured train total about13min plus R2 generation about3min; remaining startup/eval/export allowance; not a guarantee',
                              'gpu_allocation_hard_cap_minutes':45,'paid_compute':'not authorized by this plan; scheduler submission and existing CNY10 cap remain separate','after_submission_requirement':'record Beijing-time estimate with queue separated from compute/eval/export'},
              'result_impact':{'reused':['3 old R0 checkpoints','all old C0 results','existing shared R1 RGB with recalculated C2 weights'],
                               'new':['C1/C2 R1 train+test','C1/C2 R2 render+generate+train+test'],'old_results_overwritten':False,
                               'comparability':'R1 C1/C2 share exact RGB; R2 is branch-specific fresh generation because repaired parents differ. Test is previously observed, not an untouched blind benchmark.'},
              'run_gate':'Explicit human authorization receipt bound to this plan SHA256 AND integrated trainer/CLI exact hashes; no auto merge, no job submission, no downloads',
              'incomplete_policy':'Stop on first failed/incomplete action. Preserve partial candidate outputs. No automatic resubmit/retry; a new approved plan is required for another job attempt.'}
    if len(actions)!=36:raise AssertionError('36 actions required')
    write(PLAN_DIR/'plan.json',document)
    plan_sha=sha(PLAN_DIR/'plan.json')
    write(PLAN_DIR/'approval_template.NOT_APPROVED.json',{'schema_version':1,'status':'NOT_APPROVED','human_user_authorized':False,
        'action':'merge_pseudo_rng_and_selective_part3_rerun','plan_sha256':plan_sha,'output_root':NEW_ROOT,'scenes':list(SCENES),
        'integrated_source_sha256':expected,'max_jobs':3,'max_attempts_per_scene':1,'max_walltime_seconds_per_job':900,
        'issued_at':None,'trusted_user_authorization_evidence':None})
    print(json.dumps({'status':'PLANNED_NOT_APPROVED','path':str(PLAN_DIR/'plan.json'),'sha256':plan_sha,'actions':36}))


def verify_run_gate(scene,approval_path):
    if not approval_path or not Path(approval_path).is_file():raise PermissionError('Missing explicit approval receipt; no run is authorized')
    approval=load(approval_path);document=load(PLAN_DIR/'plan.json')
    if approval.get('status')!='APPROVED' or approval.get('human_user_authorized') is not True or approval.get('action')!='merge_pseudo_rng_and_selective_part3_rerun':
        raise PermissionError('Receipt does not document explicit human approval')
    if not approval.get('trusted_user_authorization_evidence') or not approval.get('issued_at'):raise PermissionError('Receipt lacks dated trusted user authorization evidence')
    if approval.get('plan_sha256')!=sha(PLAN_DIR/'plan.json') or approval.get('output_root')!=NEW_ROOT or scene not in approval.get('scenes',[]):raise PermissionError('Receipt scope differs from exact plan')
    if approval.get('max_jobs')!=3 or approval.get('max_attempts_per_scene')!=1 or approval.get('max_walltime_seconds_per_job')!=900:raise PermissionError('Receipt resource bounds differ')
    if approval.get('integrated_source_sha256')!=document['required_integrated_source_sha256']:raise PermissionError('Receipt does not approve exact patch identity')
    for p,h in document['required_integrated_source_sha256'].items():
        if sha(ROOT/p)!=h:raise PermissionError('Required reviewed product patch is not integrated exactly: '+p)
    for p,row in document['inputs'].items():
        if sha(ROOT/p)!=row['sha256']:raise ValueError('Frozen plan input changed: '+p)
    return document


def parse_limit(text):
    days=0
    if '-' in text:day,text=text.split('-',1);days=int(day)
    fields=[int(v) for v in text.split(':')]
    if len(fields)==2:return days*86400+fields[0]*60+fields[1]
    if len(fields)==3:return days*86400+fields[0]*3600+fields[1]*60+fields[2]
    raise ValueError('Unknown Slurm time format')


def run(scene,approval_path):
    document=verify_run_gate(scene,approval_path)  # before any new result writes
    job=os.environ.get('SLURM_JOB_ID','')
    if not job.isdigit() or not os.environ.get('CUDA_VISIBLE_DEVICES'):raise RuntimeError('An allocated Slurm GPU job is required')
    if len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))!=1:raise RuntimeError('Exactly one visible GPU is required')
    probe=subprocess.run(['/opt/slurm/bin/scontrol','show','job','-o',job],text=True,capture_output=True,check=True)
    match=re.search(r'\bTimeLimit=([^ ]+)',probe.stdout)
    if not match or not 60 < parse_limit(match.group(1)) <= 840:raise RuntimeError('Recovery Slurm hard time limit must be >1 minute and <=14 minutes')
    deadline_seconds=min(840,parse_limit(match.group(1))-60)
    spec=next(s for s in document['scenes'] if s['scene']==scene);output=ROOT/spec['output']
    if output.exists():raise FileExistsError('Candidate scene path already exists; this one-attempt runner never overwrites/retries it')
    started=time.monotonic();output.mkdir(parents=True)
    write(output/'runner_start.json',{'job_id':job,'approval_receipt':str(Path(approval_path).resolve()),'approval_sha256':sha(approval_path),
        'plan_sha256':sha(PLAN_DIR/'plan.json'),'scene':scene,'started_at':datetime.now(timezone.utc).isoformat(),'deadline_seconds':deadline_seconds,'scheduler_job':probe.stdout})
    completed=[]
    try:
        source=ROOT/spec['dataset_clone']['source'];dataset=ROOT/spec['dataset_clone']['target'];dataset.mkdir()
        if {p.name for p in source.iterdir()}!={'sparse','images','manifest.json'}:raise ValueError('Unexpected dataset contents')
        shutil.copytree(source/'sparse',dataset/'sparse')
        (dataset/'images').symlink_to((source/'images').resolve(),target_is_directory=True)
        shutil.copy2(source/'manifest.json',dataset/'manifest.json')
        for action in [a for a in document['actions'] if a['scene']==scene]:
            if not set(action['logical_dependencies']).issubset(completed):raise RuntimeError('Unsatisfied action dependency')
            remaining=deadline_seconds-(time.monotonic()-started)
            if remaining<45:raise TimeoutError('Insufficient bounded allocation remaining; no new action started')
            argv=list(action['argv'])
            if '--max-seconds' in argv:argv=setflag(argv,'--max-seconds',str(int(min(660,remaining-30))))
            logdir=output/'_execution'/action['id'].replace('/','_');logdir.mkdir(parents=True)
            receipt={'action':action['id'],'argv':argv,'started_at':datetime.now(timezone.utc).isoformat(),'job_id':job,'state':'RUNNING'}
            write(logdir/'start.json',receipt)
            tick=time.monotonic()
            with (logdir/'stdout.log').open('wb') as stdout,(logdir/'stderr.log').open('wb') as stderr:
                process=subprocess.Popen(argv,cwd=ROOT,stdout=stdout,stderr=stderr,start_new_session=True)
                try:code=process.wait(timeout=max(1,remaining-15))
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGUSR1)
                    try:process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGTERM)
                        try:process.wait(timeout=3)
                        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                    raise TimeoutError('Action hit scene deadline; partial outputs preserved')
            outputs=[]
            for target in action['outputs']:
                p=ROOT/target['path'];row=load(p)
                if row.get(target.get('field','status'))!=target.get('value','complete'):raise RuntimeError('Action incomplete: '+str(p))
                if action['kind']=='fit' and sha(Path(row['checkpoint']))!=row['checkpoint_sha256']:raise ValueError('Checkpoint receipt mismatch')
                outputs.append({'path':target['path'],'sha256':sha(p)})
            if code!=0:raise RuntimeError(f'Action exited {code}')
            completed.append(action['id']);write(logdir/'complete.json',{**receipt,'state':'COMPLETE','exit_code':code,'seconds':time.monotonic()-tick,'outputs':outputs})
        write(output/'runner_complete.json',{'status':'complete','actions':completed,'job_id':job,'seconds':time.monotonic()-started,'old_results_modified':False})
        print(json.dumps({'status':'complete','scene':scene,'actions':len(completed)}))
    except Exception as error:
        write(output/'runner_failed.json',{'status':'incomplete','completed':completed,'job_id':job,'error_type':type(error).__name__,'error':str(error),'seconds':time.monotonic()-started,'automatic_retry':False})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('plan','run'),required=True);parser.add_argument('--scene',choices=SCENES);parser.add_argument('--approval',type=Path);args=parser.parse_args()
    if args.mode=='plan':plan()
    else:
        if not args.scene:parser.error('--scene is required in run mode')
        run(args.scene,args.approval)
