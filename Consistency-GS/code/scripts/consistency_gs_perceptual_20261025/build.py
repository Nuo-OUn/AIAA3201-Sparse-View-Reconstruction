"""Immutable protocol, all successor stages, no allocation until launch."""
import copy, shutil
from .common import *
from .contracts import schedule
MODULE=__package__

def build():
    assert not (RUN/'planning/stages.json').exists()
    for d in ('planning','logs','checks','control','calibration'):(RUN/d).mkdir(parents=True,exist_ok=True)
    proto=dict(name='Consistency-GS true-GT perceptual and cross-mode consistency',groups=GROUPS,
        generator_training=copy.deepcopy(read(REFERENCE/'protocol.json')['generator_training']),
        updates_each=320,training_videos_each_update=2,checkpoints=[128,256,320],selected=320,
        objectives={'P0':'repair + mu*perceptual','P1':'repair + consistency + mu*perceptual'},
        perceptual=dict(backbone='ImageNet VGG16 frozen',layers=[3,8,15,22],layer_weights=[.25]*4,
            distance='feature L1',frames='all47 internal real-GT cameras of each version, averaged across two versions',
            preprocess='RGB [0,1], native full480x720, ImageNet mean/std; no crop/mask/resize in VGG',
            alpha_bar_min=.25,vae='full native causal49RGB/13latent graph; no independent frame decoding',
            gradient='exact full VAE VJP and exactly recomputed DiT; no detached RGB loss',
            mu_rule='four predetermined training-only A probes, one per scene; min(.2*median(gRepair/gPerc),.5*min(gRepair/gPerc)); freeze before any optimizer update'),
        consistency='unchanged physical internal camera RGB L1, alternating stop side, alpha_bar>=.25',
        repair='unchanged scheduler-dependent paired denoising, half loss per video',
        optimizer=read(REFERENCE/'protocol.json')['generator_training']['optimizer'],
        evaluation=dict(scenes=list(VALIDATION),modes=['normal','reverse','nonuniform'],generation_seeds=list(GEN_SEEDS),
            new_videos=48,steps=50,cfg=6,resolution=[480,720],frames=49,
            references=['G0','W0','W1'],reference_reuse='same physical cameras, GT and conditioning hashes; original A800 outputs vs new A40 disclosed',
            primary='P1-P0 separately per training seed; P0A-W0/P1A-W1 paired init/schedule, B historical comparisons unpaired',
            no_3dgs=True,no_test_rgb=True,development_scenes_previously_used=True),
        resources=dict(training='4 independent A800 emergency GPUs, each1GPU',generation='single A40 debug after all4training COMPLETE',
            calibration='one formal A800 allocation; four train jobs held without GPU until frozen-mu success',
            expected_training_gpu_hours=[32,48],expected_generation_gpu_hours=[10,14],hard_total_gpu_seconds=CAP_SECONDS,
            accounting='A800/A40 separate; actual plus full inflight; no borrowing old budgets'),
        no_download=True,no_github=True,no_trace_teacher=True,no_parameter_search=True)
    proto['generator_training']['groups']=GROUPS
    proto['generator_training']['name']=proto['name']
    proto['generator_training']['initial']='fresh original GSFixer; P0/P1 identical within each seed; A matches old W0/W1, B independent'
    proto['generator_training']['data']='Reuse frozen real-camera sequences/conditions/GT from the four existing sources; no new rendering'
    proto['generator_training']['descriptive_support_screen']='Primary P1-P0 separately in training seeds A/B; perceptual effect P0A-W0/P1A-W1; B historical comparison unpaired'
    proto['generator_training']['resources']=proto['resources']
    proto['generator_training']['inference']['tasks']=48
    proto['generator_training']['checkpoints']=[128,256,320]
    proto['generator_training']['loss']=proto['objectives']
    proto['generator_training']['training_seed']={'A':20261023,'B':20261025}
    proto['generator_training']['no_downstream_gs']=True
    write(RUN/'protocol.json',proto)
    for name in ('assets.json','scenes.json'):shutil.copy2(REFERENCE/'planning'/name,RUN/'planning'/name)
    a=read(REFERENCE/'planning/schedule.json');write(RUN/'planning/schedule_A.json',a);write(RUN/'planning/schedule.json',a)
    b=schedule(read(RUN/'planning/assets.json')['train_pairs'],seed=20261025)
    assert b!=a;write(RUN/'planning/schedule_B.json',b)
    for origin,dest in [(OLD/'data',RUN/'data'),(OLD/'planning/pairs',RUN/'planning/pairs')]:dest.symlink_to(origin,target_is_directory=True)
    assert VGG_PATH.is_file();write(RUN/'planning/vgg.json',pointer(VGG_PATH))
    tasks=[]
    for g in GROUPS:
        for pair in read(RUN/'planning/assets.json')['validation_pairs']:
            for mode in ('normal','reverse','nonuniform'):
                for seed in GEN_SEEDS:tasks.append(dict(pair=pair,model=g,mode=mode,seed=seed,training_seed=GROUPS[g]['seed'],task=f'{pair}__{g}__{mode}__s{seed}'))
    assert len(tasks)==48;write(RUN/'planning/inference.json',tasks)
    gpu=str(ROOT/'envs/gsfixer_20261012/bin/python');cpu=str(ROOT/'envs/part1/bin/python')
    def stage(name,is_gpu,command,requires,ready,wall=1200,est=(2,15),debug=False):
        return dict(name=name,gpu=is_gpu,command=command,requires=requires,ready=ready,wall_seconds=wall,
            soft_seconds=(1200 if debug else wall-(480 if wall>=3600 else 180)),hard_seconds=wall-60,
            cpus=4 if is_gpu else 2,memory='128G' if is_gpu else '16G',max_attempts=1,
            partition='debug' if debug or not is_gpu else 'emergency_gpu',gpu_type='a40' if debug else 'a800',
            estimate_minutes=list(est),export_minutes=[0,2])
    stages=[stage('preflight',False,[cpu,'-B','-m',MODULE+'.preflight'],[],'preflight.json')]
    cal=stage('calibrate',True,[gpu,'-B','-m',MODULE+'.training','--calibrate'],['preflight'],'calibration/complete.json',7200,(12,60))
    cal.update(max_attempts=8,checkpoint_receipt='calibration/checkpoint_receipt.json');stages.append(cal)
    for g in GROUPS:
        s=stage('train_'+g,True,[gpu,'-B','-m',MODULE+'.worker','--mode','train','--group',g],['calibrate'],f'training/{g}/complete.json',7200,(70,115))
        s.update(max_attempts=18,checkpoint_receipt=f'training/{g}/checkpoint_receipt.json',early_afterok=True,ready_checks={'completed_updates':320});stages.append(s)
    s=stage('generate_serial',True,[gpu,'-B','-m',MODULE+'.worker','--mode','generate'],['train_'+g for g in GROUPS],'lanes/generation/serial/complete.json',1680,(15,26),True)
    s.update(max_attempts=100,checkpoint_receipt='lanes/generation/serial/checkpoint_receipt.json',ready_checks={'count':48});stages.append(s)
    stages.append(stage('sensitivity',True,[gpu,'-B','-m',MODULE+'.report','--mode','sensitivity'],['generate_serial'],'report/sensitivity_complete.json',1680,(2,15),True))
    stages.append(stage('report',False,[gpu,'-B','-m',MODULE+'.report','--mode','summary'],['sensitivity'],'report/results.json',1800,(3,20)))
    from .controller import validate_manifest
    manifest=dict(lanes=4,cap_gpu_seconds=CAP_SECONDS,protocol_path='protocol.json',code_freeze='planning/source_freeze.json',stages=stages)
    validate_manifest(manifest);write(RUN/'planning/stages.json',manifest)
    write(RUN/'authorization.json',dict(utc=utc(),user_request='4A800 train P0/P1 two true training seeds; after all training single debug48 repairs/evaluation; no GS',
        all_stages_authorized=True,training_max_running=4,inference_max_running=1,no_same_chain_overlap=True,protective_gpu_hours=72))
    write(RUN/'prepared.json',dict(status='PREPARED_NOT_SUBMITTED',training_models=4,updates_each=320,new_videos=48,no_gs=True,stages=len(stages)))
    print(read(RUN/'prepared.json'))

if __name__=='__main__':build()
