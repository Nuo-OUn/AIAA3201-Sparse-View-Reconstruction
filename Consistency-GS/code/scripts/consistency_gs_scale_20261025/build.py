"""Freeze the entire preparation -> four training -> generation -> evaluation DAG."""
import copy
from .common import *
from .assets import prepare,NEW_TRAIN,NEW_EVAL

MODULE='scripts.consistency_gs_scale_20261025'
def build():
    assert not (RUN/'planning/stages.json').exists()
    for d in ('planning','control','logs','checks','report'):(RUN/d).mkdir(parents=True,exist_ok=True)
    protocol=dict(name='Consistency-GS 12-scene W0/W5 expansion',groups={k:dict(weight=w,training_seed=s) for k,(w,s) in GROUPS.items()},
        training_scenes=12,base_pairs=48,repetitions_per_pair=20,updates_per_model=960,
        parent='original GSFixer; fresh seed-paired LoRA; old 320 adapters never resumed',
        optimization=dict(lora_rank=32,lora_alpha=32,blocks=42,projections=336,backbone='BF16 frozen',lora='FP32',
            lr=1e-5,betas=[.9,.999],eps=1e-8,weight_decay=.01,dropout=0,text_dropout=.1,warmup=0,decay=False,clipping=False),
        losses=dict(repair='original scheduler prediction_type target, half per video; one AdamW update',
            consistency='0 or5 RGB L1 at common physical internal cameras; alpha_bar>=.25; alternating detached side; full temporal VAE exact VJP',
            perceptual_training_loss=False),video=dict(frames=49,height=480,width=720,denoising_steps=50,cfg=6),
        data=dict(old4='unchanged cached real GT pairs',new8=list(NEW_TRAIN),
            paths='Geometry/co-visibility ordered static multiview paths, not acquisition-time videos; nonuniform means monotone selection on frozen path, never RGB interpolation',
            selection='No RGB quality metric used; same geometric gates for greedy and bounded beam alternatives',
            known_camera_dependency='new parents use publisher dense SfM geometry; sparse8 colors re-extracted from eight inputs only; not sparse-only geometry recovery'),
        evaluation=dict(metric='LPIPS-VGG v0.1 learned, VGG16 backbone; NO Alex mixing',rgb='new predictions quantized to uint8 then float/255; GT original real photo bilinear resized',
            scenes_development=list(VALIDATION),scenes_locked=list(NEW_EVAL),
            modes=['normal','reverse','nonuniform'],generation_seeds=list(GEN_SEEDS),models=['G0']+list(GROUPS),videos=120,
            checkpoint='fixed960',primary='W5-W0 separately by training seed; normal separate; common physical camera intersection',
            no_formal_test_access=True,no_downstream_GS=True),
        resources=dict(max_gpu_concurrency=4,gpu='A800',partition='emergency_gpu',wall_seconds=7200,
            operational_hard_gpu_seconds=CAP_SECONDS,estimate_gpu_hours=[60,80],include_failures=True,full_inflight_reserve=True),
        authorization='User requested 4 cards and explicitly requires12 scenes before submission; previous download-only scope superseded for new run')
    write(RUN/'protocol.json',protocol)
    assets=prepare(NEW_TRAIN)
    tasks=[dict(pair=p,model=g,mode=m,seed=s,training_seed=GROUPS[g][1] if g in GROUPS else None,
        weight=WEIGHTS[g] if g in WEIGHTS else None,task=f'{p}__{g}__{m}__s{s}')
        for p in assets['validation_pairs'] for g in ['G0']+list(GROUPS) for m in ('normal','reverse','nonuniform') for s in GEN_SEEDS]
    assert len(tasks)==120 and len({r['task'] for r in tasks})==120
    # Keep each model/scene's six variants on one lane; balance five bundles per lane.
    bundles=[tasks[i:i+6] for i in range(0,len(tasks),6)]
    assignment={str(lane):dict(tasks=[r['task'] for b in bundles[lane::4] for r in b]) for lane in range(4)}
    assert all(len(v['tasks'])==30 for v in assignment.values())
    write(RUN/'planning/inference.json',tasks);write(RUN/'planning/assignment.json',assignment)
    gpu=str(ROOT/'envs/gsfixer_20261012/bin/python');cpu=str(ROOT/'envs/part1/bin/python')
    def stage(name,isgpu,command,deps,ready,wall=7200,max_attempts=1,checkpoint=None,ready_checks=None):
        d=dict(name=name,gpu=isgpu,command=command,requires=deps,ready=ready,
            wall_seconds=wall,soft_seconds=wall-480,hard_seconds=wall-60,cpus=4 if isgpu else 2,
            memory='128G' if isgpu else '32G',max_attempts=max_attempts,
            estimate_minutes=[20,110] if isgpu else [2,25],export_minutes=[0,5])
        if checkpoint:d['checkpoint_receipt']=checkpoint
        if ready_checks:d['ready_checks']=ready_checks
        return d
    stages=[stage('preflight',False,[cpu,'-B','-m',MODULE+'.preflight','--mode','raw'],[],'preflight.json')]
    for lane in range(4):
        stages.append(stage(f'prepare_{lane}',True,[gpu,'-B','-m',MODULE+'.worker','--mode','prepare','--lane',str(lane)],
            ['preflight'],f'lanes/preparation/{lane}/complete.json',max_attempts=8,checkpoint=f'lanes/preparation/{lane}/checkpoint_receipt.json'))
    stages.append(stage('data_ready',False,[cpu,'-B','-m',MODULE+'.preflight','--mode','cached'],
        [f'prepare_{i}' for i in range(4)],'data_ready.json'))
    for group in GROUPS:
        stages.append(stage('train_'+group,True,[gpu,'-B','-m',MODULE+'.worker','--mode','train','--group',group],
            ['data_ready'],f'training/{group}/complete.json',max_attempts=16,
            checkpoint=f'training/{group}/checkpoint_receipt.json',ready_checks={'completed_updates':960}))
    for lane in range(4):
        stages.append(stage(f'generate_{lane}',True,[gpu,'-B','-m',MODULE+'.worker','--mode','generate','--lane',str(lane)],
            ['train_'+g for g in GROUPS],f'lanes/generation/{lane}/complete.json',max_attempts=5,
            checkpoint=f'lanes/generation/{lane}/checkpoint_receipt.json',ready_checks={'count':30}))
    stages.append(stage('report',False,[gpu,'-B','-m',MODULE+'.report'],[f'generate_{i}' for i in range(4)],'report/results.json'))
    from .controller import validate_manifest
    manifest=dict(lanes=4,cap_gpu_seconds=CAP_SECONDS,protocol_path='protocol.json',code_freeze='planning/source_freeze.json',stages=stages)
    validate_manifest(manifest);write(RUN/'planning/stages.json',manifest)
    write(RUN/'authorization.json',dict(utc=utc(),request='4卡并行提交实验吧；补齐12场景后再提交',
        methods='W0/W5 only, two paired training seeds',training_gpu_concurrency=4,full_chain=True,
        gpu_cap_origin='new operational guard for the requested experiment, no prior ledger reused',hard_gpu_seconds=CAP_SECONDS,
        no_perceptual_loss=True,LPIPS='VGG16 metric only',no_downstream_GS=True,no_download=True))
    write(RUN/'planning/forecast.json',dict(utc=utc(),estimate_gpu_hours=[60,80],operational_cap_gpu_hours=120,
        training_seconds_per_update_historical={'W0':25.5,'W5':49.8},
        pure_training_estimate_hours=2*960*(25.5+49.8)/3600,
        generation_count=120,generation_seconds_per_video_historical=[300,400],
        preparation='10 sparse7k defect parents plus96 train/6 heldout condition caches; old54 modes reused',
        wall_after_four_continuous_resources_hours=[20,28],queue_wait='UNKNOWN',
        note='Raw CPU/path checks are not GPU proof. Measure new first8 updates and parent/condition costs separately.'))
    write(RUN/'prepared.json',dict(status='PREPARED_NOT_SUBMITTED',scenes=12,pairs=48,updates=960,models=4,videos=120,stages=len(stages)))
    print(read(RUN/'prepared.json'))

if __name__=='__main__':build()
