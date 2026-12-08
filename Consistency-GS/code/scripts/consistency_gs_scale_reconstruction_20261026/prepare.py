"""Bind four frozen scenes and four 960-step generators before downstream scores."""
import copy
import sys
from types import SimpleNamespace
import numpy as np
from .common import *
from scripts.consistency_gs_full30k_20261024.prepare import camera_contract, independent_alignment

SCALE=ROOT/'runs/consistency_gs_scale_20261025'
PREVIOUS=ROOT/'runs/consistency_gs_full30k_20261024'
SCENES=['S2-kitchen','S2-KITTI360-0000-0128-0367','treehill','tandt_train']
MODELS=['G0','W0_A','W5_A','W0_B','W5_B']
SEEDS={'W0_A':20261023,'W5_A':20261023,'W0_B':20261025,'W5_B':20261025}

def split_new_frames(frames, sparse_names, validation_names):
    names={f['name'] for f in frames}
    assert sparse_names <= names and validation_names <= names
    assert sparse_names.isdisjoint(validation_names)
    groups={'train_registered':[], 'validation':[], 'test':[]}
    for f in frames:
        key='train_registered' if f['name'] in sparse_names else 'validation' if f['name'] in validation_names else 'test'
        groups[key].append(f)
    assert len(groups['train_registered'])==8 and groups['validation'] and groups['test']
    hashes={k:{f['decoded_rgb_sha256'] for f in v} for k,v in groups.items()}
    for a,b in [('train_registered','validation'),('train_registered','test'),('validation','test')]:
        assert hashes[a].isdisjoint(hashes[b]),'Duplicate RGB content across reconstruction splits'
    return groups

def build():
    import torch
    from p4.train import validate_training_dataset
    assert os.environ.get('SLURM_JOB_ID'), 'CPU asset audit runs inside an allocation'
    assert not (RUN/'prepared.json').exists()
    environment()
    for d in ('planning','control','logs','checks','report'): (RUN/d).mkdir(parents=True,exist_ok=True)
    source_protocol=read(SCALE/'protocol.json')
    protocol=copy.deepcopy(read(PREVIOUS/'protocol.json'))
    protocol.update(created=utc(), models=MODELS, scenes=SCENES, lora_updates=960,
        training_seeds=SEEDS, cases=20, generated_clips=420,
        metrics='float RGB arithmetic per-frame PSNR, native SSIM, learned LPIPS-VGG v0.1; float reconstruction and uint8 repair scores are separate',
        independence='treehill and tandt_train excluded from 12-scene LoRA training; camera-path repair development and reconstruction test cameras separated. Publisher dense SfM dependency disclosed.',
        resource=dict(partition='emergency_gpu',qos='emergency_gpu',gpu='a800',array='0-19%8',gpus_per_task=1,
                      wall_seconds=14400,soft_seconds=13200,hard_gpu_seconds=345600,target_gpu_hours=[45,60]),
        primary='Fixed30k: W5_A-W0_A and W5_B-W0_B per scene; both versus same G0. No averaging training seeds before displaying them.',
        authorization='User explicitly chose direct full30k three-round generation/reconstruction; replaces previous no-downstream restriction only for this new run.',
        coexistence='Existing repair-evaluation jobs continue untouched; scheduler enforces account eight-GPU quota. Independent ledger.',
        limitations=['kitchen/KITTI were development scenes; KITTI pose error remains.',
                     'treehill/Train known dense-SfM cameras; sparse8 RGB only for reconstruction, not sparse-only pose recovery.',
                     'Two LoRA training seeds, one paired generation/reconstruction seed43; not two complete reconstruction seeds.',
                     'Old Alex scores cannot be combined numerically with new VGG scores; old short2000 and new full30k are different protocols.'])
    write(RUN/'protocol.json',protocol)
    models={'G0':dict(adapter=None,source='original GSFixer, no LoRA',training_seed=None)}
    stages=read(SCALE/'control/status.json')['stages']
    for name,seed in SEEDS.items():
        assert stages['train_'+name]=='COMPLETE'
        endpoint=read(SCALE/'training'/name/'endpoint_960.json')
        assert endpoint['status']=='PASS' and endpoint['updates']==960 and endpoint['optimizer_steps']==[960]
        checked(endpoint['checkpoint']); saved=torch.load(checked(endpoint['adapter']),map_location='cpu',weights_only=False)
        assert saved['group']==name and saved['completed_updates']==960
        assert saved['protocol_sha256']==digest(SCALE/'protocol.json')
        assert source_protocol['groups'][name]['training_seed']==seed
        models[name]=dict(adapter=endpoint['adapter'],endpoint=pointer(SCALE/'training'/name/'endpoint_960.json'),
                          source_protocol=pointer(SCALE/'protocol.json'),training_seed=seed,initial_hash=saved['initial_hash'])
        del saved
    for suffix in ('A','B'): assert models['W0_'+suffix]['initial_hash']==models['W5_'+suffix]['initial_hash']
    write(RUN/'planning/models.json',models)
    assets=read(SCALE/'planning/assets.json');old=read(PREVIOUS/'planning/scenes.json')
    scenes={n:copy.deepcopy(old[n]) for n in SCENES[:2]}; audits={}
    for name in SCENES[:2]:
        plan=scenes[name];assert plan['parent']==assets['scenes'][name]['parent']
        checked(plan['parent'])
        for split,rows in plan['splits'].items():
            for row in rows:checked(row['rgb'])
        audits[name]=independent_alignment(plan['evaluation_plans']['validation'])
    train_rgb=set()
    for pair in assets['train_pairs']:
        train_rgb.update(f['rgb']['sha256'] for f in read(SCALE/'planning/pairs'/f'{pair}.json')['source_pool'])
    raw=ROOT/'data/raw/consistency_gs_scale_20261025'
    for name in SCENES[2:]:
        source=assets['scenes'][name]; receipt=read(SCALE/'parents'/name/'complete.json')
        assert receipt['status']=='PASS' and receipt['iteration']==7000 and receipt['complete_optimizer_and_sampling']
        st=torch.load(checked(receipt['parent']),map_location='cpu',weights_only=False)
        assert st['iteration']==7000 and st['reason']=='complete'
        dataset=Path(source['dataset']);_,fingerprint=validate_training_dataset(dataset)
        assert fingerprint==source['dataset_fingerprint']==st['signature']['dataset_fingerprint']
        inv_path=ROOT/'runs/consistency_gs_scale_assets_20261025/camera_inventory'/f'{name}.json'
        frames=read(inv_path)['frames'];names=set(st['camera_order']);assert len(names)==8
        pair=read(SCALE/'planning/pairs'/f'{name}__p0.json')
        grouped=split_new_frames(frames,names,{f['name'] for f in pair['source_pool']})
        splits={}
        for split,fs in grouped.items():
            rows=[]
            for f in fs:
                assert f['sha256'] not in train_rgb
                path=dataset/'images'/f['name'] if split=='train_registered' else raw/f['path']
                ptr=pointer(path);assert ptr['sha256']==f['sha256']
                w=np.eye(4);w[:3]=np.asarray(f['w2c'])[:3]
                rows.append(dict(uid=f['colmap_image_id'],colmapid=f['colmap_image_id'],K=f['K_source_pixels'],w2c=w.tolist(),
                    image_name=f['name'],image_path=str(path),width=f['size'][0],height=f['size'][1],rgb=ptr,
                    physical_camera_id=f['physical_camera_id'],decoded_rgb_sha256=f['decoded_rgb_sha256']))
            if split=='train_registered':rows=sorted(rows,key=lambda c:st['camera_order'].index(c['image_name']))
            splits[split]=rows
        scenes[name]=dict(kind='p4',parent=receipt['parent'],ply=receipt['sparse_ply'],parent_protocol=st['signature'],
            splits=splits,cameras_extent=float(st['gaussians'][11]),dataset=str(dataset),
            parent_adam_steps=sorted({float(v['step']) for v in st['gaussians'][10]['state'].values()}),
            camera_inventory=pointer(inv_path),pose_source='publisher dense SfM; no fitted heldout RGB or cameras',
            initialization_points=source['initialization_points'],gaussian_count=len(st['gaussians'][1]))
        audits[name]=dict(status='PASS',split_counts={k:len(v) for k,v in splits.items()},
            train_order_exact=True,RGB_splits_disjoint=True,LoRA_training_RGB_disjoint=True,
            validation_rule='Previously fixed repair source_pool; no quality scores used',
            test_rule='All other inventory cameras outside sparse8 and fixed repair source_pool; no quality-based subsampling',
            dense_SfM_dependency=True)
        del st
    sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(SOURCE/'gsfixer/vggt'))
    from gsfixer.extrapolation.outpaint.sparse import OutpaintSparse
    from utils.camera_utils import CameraInfo
    for name,scene in scenes.items():
        for rows in scene['splits'].values():
            for c in rows:camera_contract(c)
        if 'paths' not in scene:
            entries=[dict(cam_info=CameraInfo(c['uid'],c['colmapid'],np.array(c['K']),np.array(c['w2c']),c['image_name'],c['image_path'],c['width'],c['height'])) for c in scene['splits']['train_registered']]
            dummy=SimpleNamespace(scene=SimpleNamespace(trainset=entries));np.random.seed(43);paths=[]
            for round_index in range(3):
                poses=OutpaintSparse.generate_360_degree_poses(dummy,round_index)
                assert poses.shape==(85,4,4) and np.isfinite(poses).all()
                assert np.max(np.abs(np.linalg.det(poses[:,:3,:3])-1))<1e-5
                paths.append(poses.tolist())
            scene['paths']=paths
    write(RUN/'planning/scenes.json',scenes);write(RUN/'planning/camera_audit.json',audits)
    cases=[dict(index=i,scene=s,model=m,training_seed=SEEDS.get(m),task=s+'__'+m) for i,(s,m) in enumerate((s,m) for s in SCENES for m in MODELS)]
    write(RUN/'planning/cases.json',cases)
    write(RUN/'planning/native_template.json',read(PREVIOUS/'planning/native_template.json'))
    write(RUN/'prepared.json',dict(status='PASS',utc=utc(),cases=20,clips=420,parents=4,
        models_960_and_parent_hashes_verified=True,camera_audit=audits,
        actual_GPU_gates='PENDING inside every formal allocation; CPU audit is not a GPU pass'))
    print(json.dumps(read(RUN/'prepared.json')))

if __name__=='__main__':build()
