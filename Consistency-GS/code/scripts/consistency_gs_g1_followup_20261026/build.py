"""CPU-only binding of existing assets; no new model/data preparation."""
import copy
from collections import Counter
import subprocess
import sys
from .common import *

MODULE='scripts.consistency_gs_g1_followup_20261026'

def stages():
    gpu=str(ROOT/'envs/gsfixer_20261012/bin/python');cpu=str(ROOT/'envs/part1/bin/python')
    def st(name,cmd,deps,ready,isgpu=True,wall=7200,checkpoint=None,checks=None):
        result=dict(name=name,gpu=isgpu,command=cmd,requires=deps,ready=ready,wall_seconds=wall,
            soft_seconds=wall-480 if isgpu else wall-180,hard_seconds=wall-60,cpus=4,memory='128G' if isgpu else '32G',
            max_attempts=24 if checkpoint else 1,estimate_minutes=[20,110] if isgpu else [2,25],
            estimate_scope='This allocation; safe continuation adds unknown queue/load time',export_minutes=[0,5])
        if checkpoint:result['checkpoint_receipt']=checkpoint
        if checks:result['ready_checks']=checks
        return result
    out=[]
    for g in GROUPS:
        out.append(st('train_'+g,[gpu,'-B','-m',MODULE+'.worker','--mode','train','--group',g],[],
            f'training/{g}/complete.json',checkpoint=f'training/{g}/checkpoint_receipt.json',checks={'completed_updates':960}))
    train=[s['name'] for s in out]
    for lane in range(8):
        out.append(st(f'generate_{lane}',[gpu,'-B','-m',MODULE+'.worker','--mode','generate','--lane',str(lane)],train,
            f'lanes/generation/{lane}/complete.json',wall=3600,checkpoint=f'lanes/generation/{lane}/checkpoint_receipt.json',checks={'count':6}))
    out.append(st('prepare_reconstruction',[gpu,'-B','-m',MODULE+'.reconstruction.prepare'],
        [f'generate_{i}' for i in range(8)],'reconstruction/prepare_complete.json',isgpu=False,wall=1740,checks={'cases':8,'clips':168}))
    scenes=list(read(PREDECESSOR/'planning/scenes.json'))
    for i,(scene,g) in enumerate((s,g) for s in scenes for g in GROUPS):
        task=scene+'__'+g
        item=st(f'reconstruct_{i}',[cpu,'-B','-m',MODULE+'.reconstruction.bridge','--index',str(i)],['prepare_reconstruction'],
            f'reconstruction/cases/{task}/complete.json',wall=14400,
            checkpoint=f'reconstruction/cases/{task}/checkpoint_receipt.json',checks={'iteration':30000,'clips':21,'new_optimizer_step_calls':22999})
        item['estimate_minutes']=[150,220];out.append(item)
    out.append(st('report',[gpu,'-B','-m',MODULE+'.report'],[f'reconstruct_{i}' for i in range(8)],'report/verification.json',isgpu=False,wall=1740))
    return dict(lanes=8,cap_gpu_seconds=CAP_SECONDS,protocol_path='protocol.json',code_freeze='planning/source_freeze.json',stages=out)

def build():
    assert os.environ.get('SLURM_JOB_ID'),'Preflight must use a CPU allocation'
    assert not (RUN/'preflight.json').exists()
    for d in ('planning','control','logs','checks','report','training','reconstruction'):(RUN/d).mkdir(parents=True,exist_ok=True)
    original=read(SCALE/'protocol.json');protocol=copy.deepcopy(original)
    protocol.update(name='G1 conventional normal-only paired repair, matched scale960 follow-up',
        groups={g:dict(weight=0.,training_seed=s) for g,(_,s) in GROUPS.items()},
        authorization='User: add G1 full workflow after current full30k test, submit now. Training held until durable full predecessor completion.',
        training_versions=['normal','normal'],augmentation=False,
        losses=dict(repair='Two independent noise streams on identical normal video; half loss each, one AdamW step',consistency=0.,perceptual_training_loss=False),
        comparison='G1 normal+normal; W0 normal+augmentation; W5 normal+augmentation+5RGBconsistency. G1-W5 compares full scheme, not isolated consistency.',
        evaluation=dict(repairs=48,modes=['normal','reverse','nonuniform'],generation_seeds=[42,2026],metric='LPIPS-VGG v0.1',
            reconstruction_cases=8,reconstruction_clips=168,global_steps=[7000,17000,27000,30000],reconstruction_seed=43,
            primary='Fixed30k same-seed W5-G1 and W0-G1, G1-G0; separate repair vs reconstruction tables'),
        resources=dict(max_gpu_concurrency=8,training_independent_gpus=2,generation_reconstruction_max_gpus=8,
            partition='emergency_gpu',excluded_nodes=['gpu1-36'],hard_gpu_seconds=CAP_SECONDS,target_gpu_hours=[37,49],
            include_failures=True,full_inflight_reservation=True,scope='Independent entire G1 chain, no prior budget borrowing'))
    write(RUN/'protocol.json',protocol)
    assets=read(SCALE/'planning/assets.json')
    assert len(assets['train_pairs'])==48 and len(assets['validation_pairs'])==4
    # Link immutable cached inputs; outputs stay under the new run.
    for name in ('data',):
        link=RUN/name
        if not link.exists():link.symlink_to(SCALE/name,target_is_directory=True)
        assert link.resolve()==(SCALE/name).resolve()
    for name in ('assets.json',):
        (RUN/'planning'/name).write_bytes((SCALE/'planning'/name).read_bytes())
    pairs=RUN/'planning/pairs'
    if not pairs.exists():pairs.symlink_to(SCALE/'planning/pairs',target_is_directory=True)
    assert pairs.resolve()==(SCALE/'planning/pairs').resolve()
    paired={};bindings=[]
    for g,(_,seed) in GROUPS.items():
        src=SCALE/'planning'/f'schedule_{seed}.json';rows=read(src)
        assert len(rows)==960 and Counter(r['pair'] for r in rows)==Counter({p:20 for p in assets['train_pairs']})
        assert all(r['augmentation'] in ('reverse','nonuniform') and len(r['noise_seeds'])==2 for r in rows)
        (RUN/'planning'/src.name).write_bytes(src.read_bytes());bindings.append(pointer(src))
        suffix=g[-1];left=read(SCALE/'checks'/('W0_'+suffix)/'initialization.json');right=read(SCALE/'checks'/('W5_'+suffix)/'initialization.json')
        assert left['initial_hash']==right['initial_hash']
        paired[g]=dict(initial_hash=left['initial_hash'],paired_models=['W0_'+suffix,'W5_'+suffix],
            schedule_sha256=digest(src),training_seed=seed,source=pointer(SCALE/'checks'/('W0_'+suffix)/'initialization.json'))
    write(RUN/'planning/paired_initialization.json',paired)
    # Reuse the already verified exact input pointers; runtime checked() rehashes consumed caches.
    conditions=[]
    for pair in assets['train_pairs']+assets['validation_pairs']:
        plan=read(pairs/f'{pair}.json');assert len(plan['modes']['normal'])==49
        for mode in (['normal'] if pair in assets['train_pairs'] else ['normal','reverse','nonuniform']):
            rec=read(RUN/'data'/pair/mode/'complete.json');assert rec['status']=='PASS'
            assert rec['role']==('train' if pair in assets['train_pairs'] else 'validation')
            for key in ('condition','clean') if rec['role']=='train' else ('condition',):
                ptr=rec[key];assert Path(ptr['path']).stat().st_size==ptr['bytes'];conditions.append(ptr)
            bindings.append(pointer(RUN/'data'/pair/mode/'complete.json'))
    write(RUN/'planning/input_bindings.json',dict(status='PASS',conditions=conditions,receipts=bindings,
        reused_asset_checks='Inherited validated cache receipts; consumed tensor byte hashes are checked by each worker. No claim of redundant full tensor reread in this CPU preflight.'))
    tasks=[dict(pair=p,model=g,mode=m,seed=s,training_seed=GROUPS[g][1],weight=0.,task=f'{p}__{g}__{m}__s{s}')
        for p in assets['validation_pairs'] for g in GROUPS for m in ('normal','reverse','nonuniform') for s in GEN_SEEDS]
    write(RUN/'planning/inference.json',tasks)
    write(RUN/'planning/assignment.json',{str(i):dict(tasks=[r['task'] for r in tasks[i*6:(i+1)*6]]) for i in range(8)})
    manifest=stages()
    from .controller import validate_manifest
    validate_manifest(manifest);write(RUN/'planning/stages.json',manifest)
    write(RUN/'active_manifest.json',dict(manifest='planning/stages.json',entry=MODULE+'.controller'))
    test=subprocess.run([sys.executable,'-B','-m','unittest',MODULE+'.test_contracts','-v'],cwd=ROOT,capture_output=True,text=True)
    (RUN/'logs/preflight_tests.txt').write_text(test.stdout+test.stderr)
    assert test.returncode==0,test.stdout+test.stderr
    # Freeze dependencies from both validated pipelines without touching their files.
    files={}
    for src in (SCALE/'planning/source_freeze.json',PREDECESSOR/'planning/source_freeze.json'):
        for rel,sha in read(src)['files'].items():
            assert digest(ROOT/rel)==sha,rel
            files[rel]=sha
    for path in (ROOT/'scripts/consistency_gs_g1_followup_20261026').rglob('*.py'):files[str(path.relative_to(ROOT))]=digest(path)
    for path in (RUN/'planning').glob('*.json'):files[str(path.relative_to(ROOT))]=digest(path)
    # Freeze original scene/camera/trajectory bytes, even before predecessor scores complete.
    for name in ('scenes.json','native_template.json','cases.json','models.json'):
        path=PREDECESSOR/'planning'/name;files[str(path.relative_to(ROOT))]=digest(path)
    write(RUN/'planning/source_freeze.json',dict(files=files,protocol_sha256=digest(RUN/'protocol.json')))
    verify_freeze()
    write(RUN/'preflight.json',dict(status='PASS',utc=utc(),training_pairs=48,training_scenes=12,updates_each=960,
        training_groups=2,repair_videos=48,reconstruction_cases=8,new_reconstruction_clips=168,
        source_files=len(files),gpu_checks='PENDING: native prediction/repair gradients/first8/exact cold/real reconstruction gates in formal allocations'))
    print(read(RUN/'preflight.json'))

if __name__=='__main__':build()
