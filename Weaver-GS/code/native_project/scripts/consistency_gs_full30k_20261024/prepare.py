"""Freeze inputs, train-only pose alignment and official trajectories before scores."""
import copy
import importlib.util
import sys
from types import SimpleNamespace
import numpy as np
from .common import *

def independent_alignment(plan):
    """An independent SVD fit and camera conversion, without p4.transform_w2c."""
    rows = [r for r in plan['training_trajectory'] if r['registered']]
    x = np.array([r['estimated_c2w'] for r in rows]); y = np.array([r['reference_c2w'] for r in rows])
    xc=x[:,:3,3]
    # The frozen evaluator uses the rigid inverse R.T. KITTI calibration has
    # finite precision, so quantify its nonorthogonality separately rather than
    # pretending a general matrix inverse is numerically identical.
    raw_centers=y[:,:3,3]
    yc=np.einsum('nij,nkj,nk->ni',y[:,:3,:3],y[:,:3,:3],raw_centers)
    a=xc-xc.mean(0); b=yc-yc.mean(0)
    u,s,vt=np.linalg.svd(b.T@a/len(a)); d=np.ones(3);d[-1]=np.linalg.det(u@vt)
    rotation=u@np.diag(d)@vt;scale=(s*d).sum()/np.mean(np.sum(a*a,axis=1))
    translation=yc.mean(0)-scale*rotation@xc.mean(0)
    recorded=plan['alignment']['estimated_to_reference']
    # Key names are validated against the actual frozen Sim3 schema below.
    assert np.allclose(rotation,recorded['rotation'],atol=1e-9,rtol=0)
    assert np.allclose(translation,recorded['translation'],atol=1e-9,rtol=0)
    assert abs(scale-recorded['scale']) < 1e-9
    maximum=0.
    for target in plan['targets']:
        ref=np.array(target['reference_c2w']); w=np.eye(4)
        w[:3,:3]=ref[:3,:3].T@rotation
        w[:3,3]=ref[:3,:3].T@(translation-ref[:3,3])/scale
        maximum=max(maximum,float(np.max(np.abs(w-target['model_w2c']))))
    assert maximum < 1e-9
    residual=np.linalg.norm(scale*(xc@rotation.T)+translation-yc,axis=1)
    return dict(status='PASS',fit_frames=[r['image_name'] for r in rows],scale=float(scale),
                independent_target_w2c_max_abs=maximum,center_rmse=float(np.sqrt(np.mean(residual**2))),
                camera_distribution_singular_values=np.linalg.svd(a,compute_uv=False).tolist(),
                reference_nonorthogonality_max=float(np.max(np.abs(y[:,:3,:3]@y[:,:3,:3].transpose(0,2,1)-np.eye(3)))),
                reference_transpose_inverse_center_delta_max=float(np.max(np.linalg.norm(yc-raw_centers,axis=1))),
                pose_metrics=plan['pose_metrics'],heldout_fit=False,
                scope='Coordinate/alignment implementation equivalence; does not validate estimated pose accuracy')

def camera_contract(c):
    w=np.array(c['w2c']);k=np.array(c['K']);r=w[:3,:3]
    assert w.shape==(4,4) and np.isfinite(w).all() and np.isfinite(k).all()
    assert np.allclose(r@r.T,np.eye(3),atol=1e-5) and abs(np.linalg.det(r)-1)<1e-5
    assert k[0,0]>0 and k[1,1]>0 and 0<k[0,2]<c['width'] and 0<k[1,2]<c['height']
    # For rounded calibration R, inverse and transpose differ by a bounded
    # amount proportional to ||translation||, not by a universal world epsilon.
    error=np.linalg.norm(np.linalg.inv(w)[:3,3]+r.T@w[:3,3])
    bound=np.linalg.norm(np.linalg.inv(r),2)*np.linalg.norm(np.eye(3)-r@r.T,2)*np.linalg.norm(w[:3,3])
    assert error<=bound+1e-10

def build():
    import torch
    from p4.evaluate import prepare_evaluation
    from p4.train import validate_training_dataset
    assert not (RUN/'prepared.json').exists(), 'Do not rebuild a released experiment'
    environment(); RUN.mkdir(parents=True,exist_ok=True)
    protocol=dict(schema_version=1,created=utc(),models=['G0','W0','W1'],scenes=['S2-kitchen','S2-KITTI360-0000-0128-0367','official_room6'],
      endpoint=30000,initial=7000,generation_at=[7000,17000,27000],evaluation_at=[7000,17000,27000,30000],
      clips_per_round=7,frames=49,height=480,width=720,denoising_steps=50,cfg=6,seed=43,
      training='Unchanged project_v1 native TrainManager.train, original full densification/pruning/opacity reset',
      pseudo_weight='sin((global_iteration-7000)/(30000-7000)*pi), lambda_reg=1; never reset per round',
      native_final_iteration='Native final 30000 logs backward but skips optimizer.step: 22999 new step CALLS; actual per-group Adam counters reported separately because densification can replace gradients',
      exposure='Rendering disabled, parent exposure state preserved; absent p4 exposure initialized frozen identity',
      trajectories='Native ellipse/nearest training anchors/interpolation; three paths precomputed once with seed43, shared by all models',
      real_sampling='Original native ReplayDataLoader, independent common torch seed at each real-view draw to prevent branch-dependent densification RNG altering view order',
      generated_sampling='Original StatefulRegSet, independent common torch seed at each draw; all 343 generated frames retained as native',
      metrics='float RGB, native SSIM 11x11 and LPIPS-Alex v0.1, no exposure fitting; fixed30k final, no checkpoint selection',
      resource=dict(partition='emergency_gpu',qos='emergency_gpu',gpu='a800',array='0-8%4',gpus_per_task=1,
                    wall_seconds=14400,soft_seconds=13200,hard_gpu_seconds=172800,target_gpu_hours=[23,32]),
      independence='official_room6 excluded from Consistency-GS LoRA/weight selection; previously used for original GSFixer reference; not foundation-pretraining-unseen claim',
      coexistence='W2/W5 chain continues independently; no cancellation, shared accounting or dependency',
      limitations=['kitchen/KITTI were development scenes; room is known dense-SfM camera protocol with public fallback6, not exact author split',
                  'Project reference poses used only by evaluation; pose error retained, never tuned on test scores',
                  'Single frozen LoRA training seed and generation seed; no significance claim'])
    write(RUN/'protocol.json',protocol)
    models={'G0':dict(adapter=None,source='original GSFixer')}
    for name in ('W0','W1'):
        endpoint=read(OLD/'training'/name/'endpoint_320.json')
        assert endpoint['status']=='PASS' and endpoint['updates']==320 and endpoint['optimizer_steps']==[320]
        for key in ('checkpoint','adapter'):checked(endpoint[key])
        saved=torch.load(checked(endpoint['adapter']),map_location='cpu',weights_only=False)
        assert saved['group']==name and saved['completed_updates']==320 and saved['protocol_sha256']==digest(OLD/'protocol.json')
        models[name]=dict(adapter=endpoint['adapter'],endpoint=pointer(OLD/'training'/name/'endpoint_320.json'),source_protocol=pointer(OLD/'protocol.json'))
    write(RUN/'planning/models.json',models)
    source=read(OLD/'planning/scenes.json');scenes={};audits={}
    for name in protocol['scenes'][:2]:
        old=source[name];parent=checked(old['parent']);st=torch.load(parent,map_location='cpu',weights_only=False)
        assert st['iteration']==7000 and st['camera_order']==[x['image_name'] for x in old['train']]
        dataset=Path(old['train'][0]['image_path']).parent.parent;prepared=Path(old['prepared'])
        _,fingerprint=validate_training_dataset(dataset)
        assert fingerprint==st['dataset_fingerprint'], '7k parent belongs to a different camera/geometry dataset'
        manifest=read(prepared/'manifest.json');meta={f['image_name']:f for f in manifest['frames']}
        splits={'train_registered':copy.deepcopy(old['train'])}; plans={}
        for split in ('validation','test'):
            plan=prepare_evaluation(prepared,dataset,split=split);plans[split]=plan
            splits[split]=[dict(uid=i,colmapid=i,K=t['K_colmap'],w2c=t['model_w2c'],image_name=t['image_name'],
                  image_path=str(prepared/t['processed_path']),width=t['width'],height=t['height'],
                  rgb=pointer(prepared/t['processed_path'])) for i,t in enumerate(plan['targets'])]
            assert all(t['rgb']['sha256']==meta[t['image_name']]['processed_sha256'] for t in splits[split])
        pools={s:{f['decoded_rgb_sha256'] for f in manifest['frames'] if f['split']==s} for s in ('train','validation','test')}
        assert all(not pools[a]&pools[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
        for c in splits['train_registered']:checked(c['rgb']);assert meta[c['image_name']]['split']=='train'
        audits[name]=independent_alignment(plans['validation'])
        scenes[name]=dict(kind='p4',parent=old['parent'],ply=old['ply'],parent_protocol=old['parent_protocol'],
            splits=splits,evaluation_plans=plans,cameras_extent=float(st['gaussians'][11]),
            parent_adam_steps=old['parent_adam_steps'],dataset=str(dataset),prepared=str(prepared))
        del st
    # Reuse the already independently verified native room camera/normalization record.
    base=ROOT/'runs/gsfixer_reproduction_20261012'
    room_check=base/'formal_v2/official_room6_native/evaluation_v1/native_input_check.json'; receipt=read(room_check)
    room_data=base/'datasets/official_room6';original=read(room_data/'official_input.json')
    assert receipt['status']=='OFFICIAL_NATIVE_DATASET_PASS' and receipt['official_input_sha256']==digest(room_data/'official_input.json')
    splits={}
    for split in ('train','test'):
        rows=[]
        for i,f in enumerate(receipt['frames'][split]):
            image=room_data/'images_4'/f['name']
            assert digest(image)==f['sha256']
            rows.append(dict(uid=i,colmapid=i,K=f['K'],w2c=f['w2c'],image_name=f['name'],image_path=str(image),
                             width=f['size'][0],height=f['size'][1],rgb=pointer(image)))
        splits['train_registered' if split=='train' else split]=rows
    assert len(splits['train_registered'])==6 and len(splits['test'])==39
    assert not {r['rgb']['sha256'] for r in splits['train_registered']}&{r['rgb']['sha256'] for r in splits['test']}
    parent=base/'formal_v2/official_room6_native/checkpoints/checkpoint_000002_iter007000.pt'
    st=torch.load(parent,map_location='cpu',weights_only=False)
    assert st['reason']=='generation_parent_model' and st['runtime']['iteration']==7000 and st['runtime']['generation']['next_clip']==0 and not st['runtime']['clips']
    assert st['runtime']['phase']=='generation' and st['runtime']['schedule_index']==0
    scenes['official_room6']=dict(kind='native',parent=pointer(parent),splits=splits,
       cameras_extent=float(st['gaussians']['native'][11]),parent_adam_steps=sorted({float(v['step']) for v in st['gaussians']['native'][10]['state'].values()}),
       native_input_receipt=pointer(room_check),dataset=str(room_data),validation='N/A',pose_source=receipt['pose_source'])
    del st
    # Import only the official camera path routines; no diffusion weights or CUDA.
    sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(SOURCE/'gsfixer/vggt'))
    from gsfixer.extrapolation.outpaint.sparse import OutpaintSparse
    from utils.camera_utils import CameraInfo
    np.random.seed(43)
    for name,scene in scenes.items():
        for rows in scene['splits'].values():
            for c in rows:camera_contract(c)
        entries=[dict(cam_info=CameraInfo(c['uid'],c['colmapid'],np.array(c['K']),np.array(c['w2c']),c['image_name'],c['image_path'],c['width'],c['height'])) for c in scene['splits']['train_registered']]
        dummy=SimpleNamespace(scene=SimpleNamespace(trainset=entries)); paths=[]
        # Each scene uses the same initial trajectory RNG, unaffected by other scenes/models.
        np.random.seed(43)
        for round_index in range(3):
            poses=OutpaintSparse.generate_360_degree_poses(dummy,round_index)
            assert poses.shape==(85,4,4) and np.isfinite(poses).all()
            assert np.max(np.abs(np.linalg.det(poses[:,:3,:3])-1))<1e-5
            paths.append(poses.tolist())
        scene['paths']=paths
    write(RUN/'planning/scenes.json',scenes);write(RUN/'planning/camera_audit.json',audits)
    cases=[dict(index=i,scene=scene,model=model,task=scene+'__'+model) for i,(scene,model) in enumerate((s,m) for s in protocol['scenes'] for m in protocol['models'])]
    write(RUN/'planning/cases.json',cases)
    cfg=read(base/'planning/formal_v2/official_room6_native/native_config.json')
    write(RUN/'planning/native_template.json',cfg)
    write(RUN/'prepared.json',dict(status='PASS',utc=utc(),cases=9,clips=189,parents=3,
       gpu_camera_renderer_and_cold_restore='PENDING; enforced in each formal allocation before first diffusion clip',
       independent_room_scope=protocol['independence'],camera_implementation=audits))
    print(json.dumps(read(RUN/'prepared.json')))

if __name__=='__main__':build()
