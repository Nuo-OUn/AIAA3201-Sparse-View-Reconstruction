"""CPU preparation of immutable real-photo plans and sparse-only color inputs."""
import copy, json, shutil
from collections import Counter
import numpy as np
from PIL import Image
from .common import *
from .contracts import modes, common_indices, schedule
from .path_audit import paths, observations, ASSETS, RAW
from scripts.consistency_gs_scale_assets_20261025.audit_data import unpack, binary_model

NEW_TRAIN=('bicycle','bonsai','counter','garden','stump','flowers','db_drjohnson','tandt_truck')
NEW_EVAL=('treehill','tandt_train')

def frame_row(f,scene,index):
    camera=dict(K=f['K_source_pixels'],w2c=f['w2c'],width=f['size'][0],height=f['size'][1])
    return dict(camera_id=f['physical_camera_id'],name=f['name'],original_index=index,
        rgb=dict(path=str(RAW/f['path']),sha256=f['sha256'],bytes=(RAW/f['path']).stat().st_size),
        source_rgb_sha256=f['sha256'],decoded_rgb_sha256=f['decoded_rgb_sha256'],source_split='train',
        camera=camera,source_camera=camera,gt_kind='real photograph, no interpolation or teacher',
        output_size=[720,480],resize='bilinear align_corners=False; same real RGB and rendered output scaling')

def sparse_dataset(scene,frames,excluded):
    """Known SfM geometry is disclosed; initialize colors only from eight input RGBs."""
    from p4.geometry import ColmapModel,ColmapCamera,ColmapImage,ColmapPoint,write_colmap_text,project_points
    eligible=[i for i in range(len(frames)) if i not in excluded]
    assert len(eligible)>=8
    selected=[eligible[int(i)] for i in np.linspace(0,len(eligible)-1,8).round()]
    assert len(set(selected))==8
    obs=observations(scene);cams,_=binary_model(RAW/scene/'sparse/0')
    model=ColmapModel();colors={};sourceids=[];images=[]
    dst=RUN/'datasets'/scene;dst.mkdir(parents=True,exist_ok=True);(dst/'images').mkdir(exist_ok=True)
    for i in selected:
        f=frames[i];rid=f['colmap_image_id'];r=obs[rid];c=cams[r['camera_id']]
        K=np.asarray(f['K_source_pixels']);w,h=f['size'];rgb=np.asarray(Image.open(RAW/f['path']).convert('RGB'))
        model.cameras[rid]=ColmapCamera(rid,w,h,K)
        model.images[rid]=ColmapImage(rid,rid,f['name'],np.asarray(f['w2c']))
        for x,y,pid in r['obs']:
            if pid<0:continue
            px=int(np.clip(np.floor(x*w/c['width']),0,w-1));py=int(np.clip(np.floor(y*h/c['height']),0,h-1))
            colors.setdefault(int(pid),[]).append(rgb[py,px].astype(np.float64))
        target=dst/'images'/f['name'];source=RAW/f['path']
        if not target.exists():target.symlink_to(source)
        assert digest(target)==f['sha256']
        images.append(dict(name=f['name'],sha256=f['sha256']));sourceids.append(rid)
    with (RAW/scene/'sparse/0/points3D.bin').open('rb') as stream:
        for _ in range(unpack(stream,'Q')[0]):
            pid,*v=unpack(stream,'QdddBBBd');n=unpack(stream,'Q')[0];stream.seek(n*8,1)
            if pid not in colors:continue
            color=np.rint(np.mean(colors[pid],axis=0)).astype(np.uint8)
            model.points3D[pid]=ColmapPoint(pid,np.asarray(v[:3]),color,float(v[-1]))
    assert len(model.points3D)>=1000,(scene,len(model.points3D))
    write_colmap_text(dst/'sparse/0',model)
    write(dst/'manifest.json',dict(schema_version=1,split='train',frames=images,
        test_names=[f['name'] for i,f in enumerate(frames) if i not in selected],
        provenance='publisher COLMAP geometry; points filtered to observations in sparse8; point colors recalculated exclusively from sparse8 RGB',
        known_pose_dependency='Publisher SfM used dense photos; not a sparse-only camera-recovery benchmark',
        source_manifest_sha256=digest(ASSETS/'camera_inventory'/f'{scene}.json')))
    from p4.train import validate_training_dataset
    _,fingerprint=validate_training_dataset(dst)
    return dict(dataset=str(dst),sparse_indices=selected,sparse_camera_ids=[frames[i]['physical_camera_id'] for i in selected],
        initialization_points=len(model.points3D),dataset_fingerprint=fingerprint,backend='p4',
        colors_from_sparse_inputs_only=True,evaluation_pool_excluded=bool(excluded))

def prepare(new_train):
    assert not (RUN/'planning/assets.json').exists(),'Do not rebuild frozen plans'
    old=read(OLD/'planning/assets.json');scenes=copy.deepcopy(old['scenes'])
    train=list(old['train_pairs']);val=list(old['validation_pairs']);allrows=[]
    for pair in train+val:
        source=OLD/'planning/pairs'/f'{pair}.json';row=read(source);allrows.append(row)
        write(RUN/'planning/pairs'/f'{pair}.json',row)
        target=RUN/'data'/pair;target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(OLD/'data'/pair,target_is_directory=True)
    new_train=tuple(new_train)
    assert set(new_train).issubset(NEW_TRAIN) and len(set(new_train))==len(new_train)
    for scene in new_train+NEW_EVAL:
        inv=read(ASSETS/'camera_inventory'/f'{scene}.json');frames=inv['frames'];istrain=scene in new_train
        audit_path=RUN/'planning/path_audits'/f'{scene}.json'
        audit=read(audit_path) if audit_path.exists() else paths(scene,4 if istrain else 1)
        assert len(audit['paths'])==(4 if istrain else 1)
        write(audit_path,audit)
        excluded=set() if istrain else set(audit['paths'][0]['indices'])
        info=sparse_dataset(scene,frames,excluded);pairids=[]
        for k,path in enumerate(audit['paths']):
            pool=[frame_row(frames[i],scene,i) for i in path['indices']];indices=modes(len(pool))
            pair=scene+f'__p{k}';row=dict(pair=pair,scene=scene,clip=k,role='train' if istrain else 'validation',
                source_pool=pool,modes={m:[pool[i] for i in ids] for m,ids in indices.items()},indices=indices,
                common_internal_ids=common_indices([pool[i]['camera_id'] for i in indices['normal']],
                    [pool[i]['camera_id'] for i in indices['nonuniform']])[2],path_audit=pointer(audit_path))
            write(RUN/'planning/pairs'/f'{pair}.json',row);allrows.append(row);pairids.append(pair)
        (train if istrain else val).extend(pairids)
        scenes[scene]={**info,'role':'train' if istrain else 'validation','pairs':pairids,
            'parent_pending':str(RUN/'parents'/scene/'complete.json'),'camera_quality':'Known publisher SfM with full intrinsics; not exact geometry truth'}
        print(json.dumps(dict(scene=scene,pairs=len(pairids),points=info['initialization_points'],path_check='PASS')),flush=True)
    assert len(train)==(4+len(new_train))*4 and len(val)==4 and len({r['scene'] for r in allrows if r['role']=='train'})==4+len(new_train)
    trainhash={f['rgb']['sha256'] for r in allrows if r['role']=='train' for f in r['source_pool']}
    valhash={f['rgb']['sha256'] for r in allrows if r['role']=='validation' for f in r['source_pool']}
    assert trainhash.isdisjoint(valhash)
    # The new images also have pixel hashes; the previous asset audit proves new cross-role disjointness.
    write(RUN/'planning/assets.json',dict(scenes=scenes,train_pairs=train,validation_pairs=val,
        train_scene_count=4+len(new_train),target_source='real photographs only',new_train=list(new_train),new_eval=list(NEW_EVAL),
        original_four_reused_unchanged=True,new_geometry_paths_disclosed=True,train_validation_raw_hash_disjoint=True))
    for seed in sorted(set(v[1] for v in GROUPS.values())):write(RUN/'planning'/f'schedule_{seed}.json',schedule(train,seed))
    write(RUN/'planning/preparation_assignment.json',{str(i):list((new_train+NEW_EVAL)[i::4]) for i in range(4)})
    return read(RUN/'planning/assets.json')
