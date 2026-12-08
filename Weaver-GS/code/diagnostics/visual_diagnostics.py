"""Matched repair illustrations and blind IQA diagnostics on frozen validation data."""
import collections,csv,gc,json,os,statistics,sys,time
from pathlib import Path
from scale399_qss import read,checked,pointer,atomic_json,canonical_hash,MODES,exact_candidates

H=Path('/workspace/owner_a/exp/ConsistencyGS/qss_scale399_20261108')
S=H.parent/'qss_scale399_exchange_20261108/owner_b'
OUT=H/'experiments/visual_diagnostics_20261114'
PROJECT=Path('/workspace/owner_a/project/Project_4')
SCORER_SHA='47cdb9a938f87fb2f764a80cf554bd3c39ac64e7362a9a91357cda330107bd61'
IQA_ENV=Path('/workspace/owner_b/envs/qss_official_iqa_20261107/bin/python')
METRIC_CACHE=Path('/hpc2ssd/JH_DATA/spooler/owner_a/Project_4/.cache/torch')

def configured():
    sys.path.insert(0,str(PROJECT))
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v2.entry import configure
    configure()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

def shared(path):
    p=Path(path);q=OUT/'shared_metadata'/str(p).lstrip('/')
    return q if q.exists() else p

def export_metadata():
    import torch,getpass,shutil
    user=getpass.getuser();state=torch.load(checked(read(S/'scorer/full/complete.json')['model']),map_location='cpu',weights_only=False)
    count=0
    for fp in state['sources']:
        if not any(s in Path(fp['path']).parts for s in state['validation_scenes']):continue
        owner='owner_b' if 'qss_scale399_exchange_20261108' in fp['path'] else 'owner_a'
        if owner!=user:continue
        feat=torch.load(checked(fp),map_location='cpu',weights_only=False)
        paths=[Path(fp['path']).parent/'complete.json']
        for ptr in feat['sources'].values():
            paths.extend([Path(ptr['path']).parent/'complete.json',Path(ptr['path']).parents[2]/'protocol.json'])
        for p in paths:
            q=OUT/'shared_metadata'/str(p).lstrip('/');q.parent.mkdir(parents=True,exist_ok=True)
            if q.exists():assert pointer(q)['sha256']==pointer(p)['sha256']
            else:shutil.copyfile(p,q);q.chmod(0o444)
            count+=1
    atomic_json(OUT/('metadata-'+user+'.json'),dict(status='PASS',files=count,job=os.environ['SLURM_JOB_ID']))
    print(json.dumps(dict(metadata=user,files=count)),flush=True)

def export_pixels():
    import torch,getpass,shutil
    user=getpass.getuser();state=torch.load(checked(read(S/'scorer/full/complete.json')['model']),map_location='cpu',weights_only=False)
    count=0;total=0
    for fp in state['sources']:
        if not any(s in Path(fp['path']).parts for s in state['validation_scenes']):continue
        owner='owner_b' if 'qss_scale399_exchange_20261108' in fp['path'] else 'owner_a'
        if owner!=user:continue
        feat=torch.load(checked(fp),map_location='cpu',weights_only=False)
        for ptr in feat['sources'].values():
            dest=OUT/'shared_candidates'/(ptr['sha256']+'.pt')
            if not dest.exists():
                temp=dest.with_suffix('.'+user+'.tmp');shutil.copyfile(checked(ptr),temp)
                assert pointer(temp)['sha256']==ptr['sha256'];temp.chmod(0o444);os.replace(temp,dest)
            assert dest.stat().st_size==ptr['bytes']
            count+=1;total+=ptr['bytes']
        atomic_json(OUT/('pixels-'+user+'-progress.json'),dict(files=count,bytes=total,time=time.time()))
    atomic_json(OUT/('pixels-'+user+'.json'),dict(status='PASS',files=count,bytes=total,job=os.environ['SLURM_JOB_ID']))
    print(json.dumps(dict(pixels=user,files=count,bytes=total)),flush=True)

def prepare():
    import torch
    from qss_model import QualityHead
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_GPUS_ON_NODE')
    auth=read(OUT/'authorization.json');assert auth['status']=='AUTHORIZED' and auth['exclude_W5']
    for user in ('owner_a','owner_b'):assert read(OUT/('pixels-'+user+'.json'))['status']=='PASS'
    done=read(S/'scorer/full/complete.json');mp=done['model'];assert mp['sha256']==SCORER_SHA
    state=torch.load(checked(mp),map_location='cpu',weights_only=False)
    scenes=sorted(state['validation_scenes']);assert len(scenes)==21 and len(state['train_scenes'])==91
    head=QualityHead();head.load_state_dict(state['state'],strict=True);head.eval();torch.set_num_threads(2)
    entries=[]
    for fp in state['sources']:
        if not any(s in Path(fp['path']).parts for s in scenes):continue
        feat=torch.load(checked(fp),map_location='cpu',weights_only=False)
        assert feat['subset']=='validation' and not feat['features_use_GT']
        meta=read(shared(Path(fp['path']).parent/'complete.json'));entry=meta['request']['entry'];plan=read(checked(entry['plan']))
        mapping=exact_candidates([f['camera_id'] for f in plan['modes']['normal']],{m:[f['camera_id'] for f in plan['modes'][m]] for m in MODES})
        assert mapping==feat['candidate_indices']
        with torch.no_grad():scores=head((feat['vectors']-state['mean'])/state['std']*state['input_mask'])
        choices=[max(row,key=lambda m:float(scores[t,MODES.index(m)])) for t,row in enumerate(mapping)]
        candidate_receipts={m:pointer(shared(Path(p['path']).parent/'complete.json')) for m,p in feat['sources'].items()}
        # Blind workers receive only images, physical alignment and sparse references.
        # Feature tensors and labels are separate offline inputs, never model inputs.
        blind=dict(scene=feat['scene'],view=feat['view'],stage=feat['parent_iteration'],pair=feat['pair'],
            plan=entry['plan'],candidates={m:dict(v,path=str(OUT/'shared_candidates'/(v['sha256']+'.pt'))) for m,v in feat['sources'].items()},original_candidates=feat['sources'],candidate_receipts=candidate_receipts,mapping=mapping,
            references=[plan['modes']['normal'][i] for i in (0,48)],
            target_camera_ids=feat['camera_ids'],qss_choices=choices,scorer=mp)
        bp=OUT/'blind_inputs'/(feat['pair']+'.json');atomic_json(bp,blind)
        entries.append(dict(scene=feat['scene'],view=feat['view'],stage=feat['parent_iteration'],pair=feat['pair'],
                            blind=pointer(bp),feature=fp,entry=entry))
    assert {(e['scene'],e['view'],e['stage']) for e in entries}=={(s,v,t) for s in scenes for v in (3,6,9) for t in (7000,17000,27000)}
    chosen=[next(e for e in entries if e['scene']==s and e['view']==6 and e['stage']==7000) for s in scenes[:4]]
    # Bind the same already-used training protocol; only endpoint differs.
    first=read(chosen[0]['blind']['path']);cache=Path(first['original_candidates']['normal']['path'])
    protocol=pointer(shared(cache.parents[2]/'protocol.json'))
    assert read(checked(protocol))['updates_per_model']==1000
    for name in ('vgg16-397923af.pth','vgg.pth'):assert (METRIC_CACHE/'hub/checkpoints'/name).is_file()
    endpoints={m:pointer(r/'training'/m/'endpoint_1000.json') for m,r in [('G1',H),('W0',S)]}
    for name,ep in endpoints.items():
        saved=torch.load(checked(read(checked(ep))['adapter']),map_location='cpu',weights_only=False)
        assert saved['group']==name and saved['completed_updates']==1000 and saved['protocol_sha256']==protocol['sha256']
        del saved
    model_env=read('/workspace/owner_b/exp/ConsistencyGS/qss_decisive_B_20261107/environment_ready.json')
    assert model_env['status']=='PASS' and Path(model_env['python'])==IQA_ENV
    tasks=[]
    # Interleave methods so first three-scene matched results arrive early.
    for k in range(7):
        batch=[e for e in entries if e['scene'] in scenes[k*3:k*3+3]]
        assert len(batch)==27
        for kind in ('PRIQA','CrossScore','metrics'):
            tasks.append(dict(key=kind+'_'+str(k),kind=kind,entries=batch,wall_seconds=1800 if kind=='metrics' else 2700))
        if k<4:tasks.append(dict(key='repair_'+str(k),kind='repair',entries=[chosen[k]],wall_seconds=2700))
    manifest=dict(status='READY',revision=Path(__file__).resolve().parent.name,scorer=mp,scenes=scenes,entries=entries,tasks=tasks,protocol=protocol,endpoints=endpoints,
        iqa_environment=pointer('/workspace/owner_b/exp/ConsistencyGS/qss_decisive_B_20261107/environment_ready.json'),
        repair_sample_policy='First four lexicographically sorted validation scenes, 6-view/7k; selected before new scores',
        no_training=True,no_30k=True,exclude_W5=True,metric_cache=str(METRIC_CACHE),time=time.time())
    for t in tasks:t['account']='owner_b' if t['kind'] in ('PRIQA','CrossScore') else 'owner_a'
    for t in tasks:atomic_json(OUT/'tasks'/(t['key']+'.json'),t)
    atomic_json(OUT/'manifest.json',manifest)
    print(json.dumps(dict(stage='PREPARED',packets=len(entries),tasks=len(tasks),max_gpu_hours=sum(t['wall_seconds'] for t in tasks)/3600)),flush=True)

def arrays(b):
    import torch
    values={};plan=read(checked(b['plan']))
    for m,ptr in b['candidates'].items():
        v=torch.load(checked(ptr),map_location='cpu',weights_only=False)
        assert list(v['rgb_uint8'].shape)==[49,480,720,3] and v['rgb_uint8'].dtype==torch.uint8
        assert v['camera_ids']==[f['camera_id'] for f in plan['modes'][m]]
        values[m]=v['rgb_uint8']
    return values

def score_task(task):
    import torch,numpy as np
    from qssd_official_recovery import PRIQA,CrossScore
    from scale399_features import TargetReadBarrier
    from qss_features import photo
    variant=task['kind'];model=PRIQA() if variant=='PRIQA' else CrossScore();start=time.time()
    for j,e in enumerate(task['entries']):
        b=read(checked(e['blind']));dest=OUT/'scores'/variant/(b['pair']+'.json');assert not dest.exists()
        plan=read(checked(b['plan']));normal=plan['modes']['normal'];refs_frames=b['references']
        targets=[f for m in MODES for f in plan['modes'][m]]
        barrier=TargetReadBarrier(dict(splits=dict(train_registered=refs_frames,test=targets)));sys.addaudithook(barrier.hook)
        try:
            refs=torch.stack([photo(f) for f in refs_frames]);centers=[np.linalg.inv(np.asarray(f['camera']['w2c']))[:3,3] for f in refs_frames]
            vals=arrays(b);rows=[]
            for t in range(1,48):
                center=np.linalg.inv(np.asarray(normal[t]['camera']['w2c']))[:3,3]
                ref=refs[[int(np.argmin([np.linalg.norm(center-c) for c in centers]))]] if variant=='PRIQA' else refs
                scores={};support={}
                for m,i in b['mapping'][t].items():scores[m],support[m]=model(vals[m][i].float()/255.,ref)
                rows.append(dict(index=t,camera_id=b['target_camera_ids'][t],scores=scores,choice=max(scores,key=scores.get),support=support))
            assert not barrier.denied
            atomic_json(dest,dict(status='PASS',input=e['blind'],rows=rows,variant=variant,job=os.environ['SLURM_JOB_ID'],target_GT_reads=0))
        finally:barrier.active=False
        del vals;gc.collect();torch.cuda.empty_cache()
        atomic_json(OUT/'progress'/(task['key']+'.json'),dict(done=j+1,total=len(task['entries']),seconds=time.time()-start,time=time.time()))

def metric_values(metric,x,y):
    import torch,math
    assert x.shape==y.shape and x.dtype==torch.float32 and y.dtype==torch.float32
    # Public PSNR uses view(); PNG-loaded tensors are contiguous, whereas the
    # native generator yields a permuted CHW view. This changes layout only.
    x=x.contiguous();y=y.contiguous()
    with torch.inference_mode():
        v=dict(psnr=float(metric.psnr(x,y).mean()),ssim=float(metric.ssim(x,y)),lpips=float(metric.perceptual(x,y).mean()),rgb_mae=float((x-y).abs().mean()))
    assert all(math.isfinite(x) for x in v.values())
    return v

def metrics_task(task):
    import torch,numpy as np,io
    from PIL import Image
    from gsfixer_public_metric.metric import Metrics,PROTOCOL
    metric=Metrics(device='cuda',threads=4,cache=METRIC_CACHE);start=time.time()
    for j,e in enumerate(task['entries']):
        b=read(checked(e['blind']));plan=read(checked(b['plan']));vals=arrays(b);rows=[]
        for t in range(1,48):
            target=checked(plan['modes']['normal'][t]['rgb']);y=metric.read(target);by={}
            for m,i in b['mapping'][t].items():
                # PNG roundtrip exactly matches the public file metric, without persistent duplicate images.
                buf=io.BytesIO();Image.fromarray(vals[m][i].numpy()).save(buf,format='PNG');buf.seek(0)
                x=metric.read(buf);by[m]=metric_values(metric,x,y)
            rows.append(dict(index=t,camera_id=b['target_camera_ids'][t],candidates=by))
        atomic_json(OUT/'official_candidate_metrics'/(b['pair']+'.json'),dict(status='PASS',input=e['blind'],rows=rows,protocol=PROTOCOL,job=os.environ['SLURM_JOB_ID']))
        del vals;gc.collect();torch.cuda.empty_cache()
        atomic_json(OUT/'progress'/(task['key']+'.json'),dict(done=j+1,total=len(task['entries']),seconds=time.time()-start,time=time.time()))

def repair_task(task):
    import torch,shutil,importlib
    from PIL import Image
    from gsfixer_public_metric.metric import Metrics,PROTOCOL
    manifest=read(OUT/'manifest.json');e=task['entries'][0];b=read(checked(e['blind']));entry=e['entry']
    plan=read(checked(entry['plan']));condition=read(checked(entry['input_receipts']['normal']))['condition'];checked(condition)
    old=read(checked(b['candidate_receipts']['normal']));assert old['identity']['condition']==condition
    root=OUT/'repair'/e['scene'];root.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(checked(manifest['protocol']),root/'protocol.json')
    atomic_json(root/'planning/pairs'/(e['pair']+'.json'),plan)
    tasks=[dict(pair=e['pair'],model=m,mode='normal',seed=43,task=e['pair']+'__'+m+'__normal__s43') for m in ['G0','G1']]
    atomic_json(root/'planning/inference.json',tasks)
    for m,ptr in manifest['endpoints'].items():atomic_json(root/'training'/m/'endpoint_1000.json',read(checked(ptr)))
    from scripts.consistency_gs_scale_20261025 import common,inference,metrics
    for mod in [common,inference]:
        mod.RUN=root;mod.GROUPS={'G1':(0.,20261023),'W0':(0.,20261023)}
        mod.folder=lambda pair,mode:Path(entry['samples_root'])/'data'/entry['source_pair']/mode
    # Preserve the frozen sampler; use the public metric implementation for all new scored outputs.
    class OfficialMetric:
        def __init__(self):self.m=Metrics(device='cuda',threads=4,cache=METRIC_CACHE)
        def __call__(self,x,y):
            v=metric_values(self.m,x[None].float().cuda(),y[None].float().cuda());return dict(psnr=v['psnr'],ssim=v['ssim'],lpips_vgg=v['lpips'],rgb_mae=v['rgb_mae'],metric_protocol=PROTOCOL)
    metrics.Metric=OfficialMetric
    generated={}
    for row in tasks:
        recovery=OUT/'recovery'/('postgeneration-'+task['key']+'.json')
        if row['model']=='G0' and recovery.exists():
            r=read(recovery);assert r['status']=='EXACT_POSTGENERATION_RECOVERY' and r['task']==pointer(OUT/'tasks'/(task['key']+'.json'))
            cache=torch.load(checked(r['cache']),map_location='cpu',weights_only=False)
            state=torch.load(checked(r['checkpoint']),map_location='cpu',weights_only=False)
            # The recovery evidence was inspected from the original complete
            # sampler checkpoint, including its nested state schema.
            assert pointer(root/'generation'/row['task']/'latest.json')==r['latest']
            assert cache['identity']==dict(task=row,condition=condition,adapter=None)
            assert state['job_id']==r['old_job'] and state['protocol_sha256']==manifest['protocol']['sha256']
            assert state['state']['identity']==cache['identity'] and state['state']['next_step']==50 and len(state['state']['seconds'])==50
            assert state['state_fingerprint']==r['state_fingerprint']
            assert cache['camera_ids']==[f['camera_id'] for f in plan['modes']['normal']]
            from qss_features import photo
            metric=OfficialMetric();rows=[]
            for i in range(1,48):
                rows.append(dict(index=i,camera_id=cache['camera_ids'][i],**metric(cache['rgb_uint8'][i].permute(2,0,1).float()/255.,photo(plan['modes']['normal'][i]))))
            dest=root/'generation'/row['task'];atomic_json(dest/'metrics.json',dict(rows=rows,metric_protocol=PROTOCOL))
            atomic_json(dest/'complete.json',dict(status='PASS',identity=cache['identity'],cache=r['cache'],metrics=pointer(dest/'metrics.json'),steps=50,seed=43,
                recovery=pointer(recovery),sampler_job=r['old_job'],metric_job=os.environ['SLURM_JOB_ID'],no_resampling=True))
            del cache,state,metric
        else:
            code=inference.run(row['task']);assert code==0,code
        done=read(root/'generation'/row['task']/'complete.json');assert done['identity']['condition']==condition and done['steps']==50 and done['seed']==43
        generated[row['model']]=done['cache']
    vals=arrays(b);control=torch.load(checked(entry['control']),map_location='cpu',weights_only=False)
    assert control['camera_ids']==b['target_camera_ids']
    gen={m:torch.load(checked(p),map_location='cpu',weights_only=False)['rgb_uint8'] for m,p in generated.items()}
    records=[]
    for t in range(1,48):
        mode=b['qss_choices'][t];idx=b['mapping'][t][mode];folder=root/'png'/('%02d'%t);folder.mkdir(parents=True,exist_ok=True)
        images=dict(G0=gen['G0'][t],G1=gen['G1'][t],W0=vals['normal'][t],QSS=vals[mode][idx],
                    defect=(control['control_rgb'][t].permute(1,2,0).clamp(0,1)*255).round().byte())
        for m,img in images.items():Image.fromarray(img.numpy()).save(folder/(m+'.png'))
        shutil.copyfile(checked(plan['modes']['normal'][t]['rgb']),folder/'GT.png')
        records.append(dict(index=t,camera_id=b['target_camera_ids'][t],choice=mode,source_frame=idx,files={m:pointer(folder/(m+'.png')) for m in [*images,'GT']}))
    atomic_json(root/'complete.json',dict(status='PASS',input=e['blind'],condition=condition,generated=generated,records=records,
        same_defect_parent=entry['parent'],QSS_is_selection_from_W0_three_mode_pool=True,no_W5=True,job=os.environ['SLURM_JOB_ID']))

def work(path):
    import torch
    task=read(path)
    if task['kind']=='repair':configured()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name(0)
    torch.set_num_threads(4);task=read(path);started=time.time()
    if task['kind'] in ('PRIQA','CrossScore'):score_task(task)
    elif task['kind']=='metrics':metrics_task(task)
    elif task['kind']=='repair':repair_task(task)
    else:raise ValueError(task['kind'])
    atomic_json(OUT/'completed'/(task['key']+'.json'),dict(status='COMPUTED_WAITING_SLURM_0_0',task=pointer(path),job=os.environ['SLURM_JOB_ID'],seconds=time.time()-started))

if __name__=='__main__':
    if sys.argv[1]=='prepare':configured();prepare()
    elif sys.argv[1]=='metadata':export_metadata()
    elif sys.argv[1]=='pixels':export_pixels()
    else:work(sys.argv[1])
