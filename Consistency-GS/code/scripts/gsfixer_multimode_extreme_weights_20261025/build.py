"""Prepare four fresh coefficients and all successors; never launch or overwrite here."""
import copy
import shutil
from .common import *

MODULE = 'scripts.gsfixer_multimode_extreme_weights_20261025'

def build():
    assert not (RUN/'planning/stages.json').exists(), 'Existing experiment is immutable'
    for d in ('planning','logs','control','checks'):
        (RUN/d).mkdir(parents=True,exist_ok=True)
    protocol=copy.deepcopy(read(REFERENCE/'protocol.json'))
    protocol.update(name='Additional consistency coefficients 10, 15, 20 and 50',weights=WEIGHTS,models=list(WEIGHTS),
        source_run=str(RUN),reference_sweep=str(REFERENCE),wait_for=str(REFERENCE),
        generator_training_policy='Four fresh same-initialization A800 LoRAs; normal+augmentation; only coefficients 10/15/20/50 change',
        generator_updates=320,new_repairs=TASK_COUNT,new_gs_cases=TASK_COUNT,
        compare_archived=['W0','W01','W05','W1','W2','W5'],
        primary='Fixed320 LoRA, normal mode, independent GS validation after2000; new10/15/20/50 versus frozen0/.1/.5/1/2/5, all outcomes retained',
        resources=dict(gpu='A800',partition='emergency_gpu',lanes=4,training_lanes=4,
            generation_lanes=4,reconstruction_lanes=4,hard_gpu_seconds=CAP_SECONDS,
            estimate_gpu_hours=[24,30],estimated_elapsed_hours_four_available=[6,8],
            include_failures=True,include_full_inflight=True))
    protocol.pop('old_W01',None)
    protocol['generator_training'].update(groups={k:f'normal+augmentation; consistency={v}' for k,v in WEIGHTS.items()},
        resources=protocol['resources'],descriptive_support_screen='All ten fixed weights reported; no automatic expansion, single training seed')
    protocol['generator_training']['inference']['tasks']=TASK_COUNT
    write(RUN/'protocol.json',protocol)
    for name in ('assets.json','schedule.json','scenes.json'):
        shutil.copy2(REFERENCE/'planning'/name,RUN/'planning'/name)
    for source,dest in [(OLD/'data',RUN/'data'),(OLD/'planning/pairs',RUN/'planning/pairs')]:
        dest.symlink_to(source,target_is_directory=True)
    tasks=[];assignment={}
    for group in WEIGHTS:
        for pair in read(RUN/'planning/assets.json')['validation_pairs']:
            lane=str(len(assignment));subset=[]
            for mode in ('normal','reverse','nonuniform'):
                for seed in GEN_SEEDS:
                    row=dict(pair=pair,model=group,mode=mode,seed=seed,task=f'{pair}__{group}__{mode}__s{seed}')
                    tasks.append(row);subset.append(row['task'])
            assignment[lane]=dict(model=group,pair=pair,tasks=subset)
    assert len(tasks)==len({r['task'] for r in tasks})==TASK_COUNT
    assert len(assignment)==LANE_COUNT and all(len(v['tasks'])==6 for v in assignment.values())
    write(RUN/'planning/inference.json',tasks);write(RUN/'planning/assignment.json',assignment)
    gpu=str(ROOT/'envs/gsfixer_20261012/bin/python');cpu=str(ROOT/'envs/part1/bin/python')
    worker=[gpu,'-B','-m',MODULE+'.worker']
    def stage(name,is_gpu,command,requires,ready,wall=1200,estimate=(2,12)):
        return dict(name=name,gpu=is_gpu,command=command,requires=requires,ready=ready,
            wall_seconds=wall,soft_seconds=wall-(480 if wall>=3600 else 180),hard_seconds=wall-60,
            cpus=4 if is_gpu else 2,memory='128G' if is_gpu else '16G',max_attempts=1,
            estimate_minutes=list(estimate),export_minutes=[0,2])
    stages=[stage('preflight',False,[cpu,'-B','-m',MODULE+'.preflight'],[],'preflight.json')]
    for group in WEIGHTS:
        s=stage('train_'+group,True,worker+['--mode','train','--group',group],['preflight'],
            f'training/{group}/complete.json',7200,(60,115))
        s.update(max_attempts=8,checkpoint_receipt=f'training/{group}/checkpoint_receipt.json',ready_checks={'completed_updates':320})
        stages.append(s)
    for lane,rows in assignment.items():
        s=stage('generate_'+lane,True,worker+['--mode','generate','--lane',lane],['train_'+rows['model']],
            f'lanes/generation/{lane}/complete.json',3600,(30,55))
        s.update(max_attempts=4,checkpoint_receipt=f'lanes/generation/{lane}/checkpoint_receipt.json',ready_checks={'count':6})
        stages.append(s)
    deps=['generate_'+lane for lane in assignment]
    stages.append(stage('prepare_gs',False,[cpu,'-B','-m',MODULE+'.worker','--mode','prepare_gs'],deps,'gs_prepared.json'))
    for lane in assignment:
        # New wrapper reuses the validated shared Git and same-source sm80 overlay.
        # The old wrapper's frozen allowlist is deliberately left unchanged.
        command=[gpu,'-B','-m',MODULE+'.gs_entry','--mode','gs','--lane',lane]
        s=stage('gs_'+lane,True,command,['prepare_gs'],f'lanes/reconstruction/{lane}/complete.json',1800,(5,20))
        s.update(max_attempts=4,checkpoint_receipt=f'lanes/reconstruction/{lane}/checkpoint_receipt.json',ready_checks={'count':6})
        stages.append(s)
    stages.append(stage('sensitivity',True,[gpu,'-B','-m',MODULE+'.report','--mode','sensitivity'],deps,
        'report/sensitivity_complete.json',900,(1,8)))
    stages.append(stage('report',False,[gpu,'-B','-m',MODULE+'.report','--mode','summary'],
        ['gs_'+lane for lane in assignment]+['sensitivity'],'report/results.json',1800,(2,12)))
    from .controller import validate_manifest
    manifest=dict(lanes=4,cap_gpu_seconds=CAP_SECONDS,protocol_path='protocol.json',code_freeze='planning/source_freeze.json',stages=stages)
    validate_manifest(manifest);write(RUN/'planning/stages.json',manifest)
    write(RUN/'authorization.json',dict(utc=utc(),user_request='提交一致性权重为10,15,20，50的实验，4A800emergecy并行训练、生成和测试。',
        scope='Four fresh320 LoRAs ->48 new full repairs ->48 matched2000 GS ->full evaluation',
        all_stages_authorized=True,max_gpu_concurrency=4,hard_gpu_seconds=CAP_SECONDS,
        prior_results_immutable=True,no_test=True,no_download=True,no_github=True))
    write(RUN/'planning/forecast.json',dict(utc=utc(),source=str(HIGH_REFERENCE/'report/runtime.json'),previous_two_arm_actual_gpu_seconds=43946,linear_four_arm_estimate_seconds=87892,
        previous_train_positive_seconds=[17058,17263,17451],previous_generate12_seconds=[4246,4301,4515],
        previous_gs12_seconds=[646,657,781],estimated_new_gpu_hours=[24,30],protective_hard_gpu_hours=CAP_SECONDS/3600,
        critical_path_hours=[6,8],training_concurrency=4,generation_gs_concurrency=4,queue_wait='UNKNOWN',
        note='Four scientific training arms each need one GPU; no unrequested replicas or DDP/batch changes to fill four devices'))
    write(RUN/'prepared.json',dict(status='PREPARED_NOT_SUBMITTED',training_models=len(WEIGHTS),updates_each=320,videos=TASK_COUNT,gs_cases=TASK_COUNT,stages=len(stages)))
    print(read(RUN/'prepared.json'))

if __name__=='__main__':build()
