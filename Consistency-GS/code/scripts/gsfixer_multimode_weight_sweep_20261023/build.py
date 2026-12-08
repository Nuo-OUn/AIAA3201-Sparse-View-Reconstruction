"""Prepare the complete sweep, without starting any GPU before predecessor completion."""
import copy
import shutil
from .common import *

def build():
    assert not (RUN/'planning/stages.json').exists(), 'Never overwrite an existing experiment'
    for d in ('planning','logs','control','checks'):(RUN/d).mkdir(parents=True,exist_ok=True)
    protocol=read(PREVIOUS_GS/'protocol.json')
    protocol.update(name='Multimode consistency coefficient ablation',weights=WEIGHTS,models=list(WEIGHTS),
        source_run=str(RUN),historical_generation_source=protocol['source_run'] if 'source_run' in protocol else str(OLD),
        generator_training=read(OLD/'protocol.json'),
        generator_training_policy='Four fresh identical zero-B LoRAs on A800; all use normal+augmentation, only RGB consistency coefficient varies',
        old_W01='Historical G2 A40320 retained; W01 is concurrent matched-A800 reference, not assumed numerically identical',
        wait_for=str(PREVIOUS_GS),generator_updates=320,new_repairs=48,new_gs_cases=48,
        compare_archived=['G0 original','G1 normal-only paired training','G2 old A40 coefficient0.1','REAL_ONLY 3D continuation'],
        no_test_rgb=True,no_download=True,no_auto_parameter_search=True,
        primary='Fixed320 LoRA, normal mode; independent validation after exactly2000 GS updates; compare each weight to W0 and W01',
        resources=dict(gpu='A800',partition='emergency_gpu',lanes=4,hard_gpu_seconds=115200,
            estimate_gpu_hours=[16,24],estimated_elapsed_hours_four_available=[4,7],include_failures=True,include_full_inflight=True))
    protocol['generator_training'].update(groups={k:f'normal+augmentation; consistency={v}' for k,v in WEIGHTS.items()},
        loss='(Lrepair1+Lrepair2)/2 + weight*LcommonRGB when alpha_bar>=.25; all arms retain augmentation',
        no_downstream_gs=False,resources=protocol['resources'])
    protocol['generator_training']['inference']['tasks']=48
    protocol['generator_training']['descriptive_support_screen']='Fixed comparisons to W0 and W01; normal mode primary; paired seeds and scenes reported, no significance or automatic search'
    write(RUN/'protocol.json',protocol)
    for n in ('assets.json','schedule.json'):shutil.copy2(OLD/'planning'/n,RUN/'planning'/n)
    shutil.copy2(PREVIOUS_GS/'planning/scenes.json',RUN/'planning/scenes.json')
    for source,dest in [(OLD/'data',RUN/'data'),(OLD/'planning/pairs',RUN/'planning/pairs')]:
        dest.symlink_to(source,target_is_directory=True)
    tasks=[]
    for group in WEIGHTS:
        for pair in read(RUN/'planning/assets.json')['validation_pairs']:
            for mode in ('normal','reverse','nonuniform'):
                for seed in GEN_SEEDS:
                    tasks.append(dict(pair=pair,model=group,mode=mode,seed=seed,task=f'{pair}__{group}__{mode}__s{seed}'))
    assert len(tasks)==len({t['task'] for t in tasks})==48
    write(RUN/'planning/inference.json',tasks)
    p=str(ROOT/'envs/gsfixer_20261012/bin/python');cpu=str(ROOT/'envs/part1/bin/python')
    base=[p,'-B','-m','scripts.gsfixer_multimode_weight_sweep_20261023.worker']
    def stage(name,gpu,command,requires,ready,**more):
        wall=7200 if gpu else 1200
        return dict(name=name,gpu=gpu,command=command,requires=requires,ready=ready,
            wall_seconds=wall,soft_seconds=wall-480,hard_seconds=wall-60,cpus=4 if gpu else 2,memory='128G' if gpu else '16G',
            max_attempts=1,estimate_minutes=[60,110] if gpu else [2,12],export_minutes=[0,2],**more)
    stages=[stage('preflight',False,[cpu,'-B','-m','scripts.gsfixer_multimode_weight_sweep_20261023.preflight'],[],
        'preflight.json')]
    for group in WEIGHTS:
        s=stage('train_'+group,True,base+['--mode','train','--group',group],['preflight'],f'training/{group}/complete.json')
        s.update(max_attempts=8,checkpoint_receipt=f'training/{group}/checkpoint_receipt.json',ready_checks={'completed_updates':320})
        stages.append(s)
    for group in WEIGHTS:
        s=stage('generate_'+group,True,base+['--mode','generate','--group',group],['train_'+group],f'lanes/generation/{group}/complete.json')
        s.update(max_attempts=4,checkpoint_receipt=f'lanes/generation/{group}/checkpoint_receipt.json',ready_checks={'count':12})
        stages.append(s)
    deps=['generate_'+g for g in WEIGHTS]
    stages.append(stage('prepare_gs',False,[cpu,'-B','-m','scripts.gsfixer_multimode_weight_sweep_20261023.worker','--mode','prepare_gs'],deps,'gs_prepared.json'))
    for group in WEIGHTS:
        s=stage('gs_'+group,True,base+['--mode','gs','--group',group],['prepare_gs'],f'lanes/reconstruction/{group}/complete.json')
        s.update(max_attempts=4,wall_seconds=2400,soft_seconds=2040,hard_seconds=2340,estimate_minutes=[10,30],
            checkpoint_receipt=f'lanes/reconstruction/{group}/checkpoint_receipt.json',ready_checks={'count':12})
        stages.append(s)
    sensitivity=stage('sensitivity',True,[p,'-B','-m','scripts.gsfixer_multimode_weight_sweep_20261023.report','--mode','sensitivity'],deps,'report/sensitivity_complete.json')
    sensitivity.update(wall_seconds=1800,soft_seconds=1560,hard_seconds=1740,estimate_minutes=[3,20]);stages.append(sensitivity)
    stages.append(stage('report',False,[p,'-B','-m','scripts.gsfixer_multimode_weight_sweep_20261023.report','--mode','summary'],
        ['gs_'+g for g in WEIGHTS]+['sensitivity'],'report/results.json'))
    from .controller import validate_manifest
    mf=dict(lanes=4,cap_gpu_seconds=115200,protocol_path='protocol.json',code_freeze='planning/source_freeze.json',stages=stages)
    validate_manifest(mf);write(RUN/'planning/stages.json',mf)
    # Sources of the still-running predecessor are finalized ONLY after it is complete.
    files={}
    for folder in [ROOT/'scripts/gsfixer_multimode_weight_sweep_20261023']:
        for f in folder.glob('*.py'):files[str(f.relative_to(ROOT))]=digest(f)
    for f in (RUN/'planning').glob('*.json'):files[str(f.relative_to(ROOT))]=digest(f)
    write(RUN/'planning/candidate_freeze.json',dict(protocol_sha256=digest(RUN/'protocol.json'),files=files))
    write(RUN/'authorization.json',dict(utc=utc(),scope='Four emergency A800; weight0/0.5/1 plus matched0.1, all through fresh generation and actualGS',
        requires_previous_complete=True,previous=str(PREVIOUS_GS),all_stages_authorized=True,hard_gpu_seconds=115200,
        historical_results_immutable=True,no_new_gpu_before_previous=True))
    write(RUN/'prepared.json',dict(status='PREPARED_WAITING_FOR_PREVIOUS',training_models=4,updates_each=320,videos=48,gs_cases=48,stages=len(stages)))
    print(read(RUN/'prepared.json'))

if __name__=='__main__':build()
