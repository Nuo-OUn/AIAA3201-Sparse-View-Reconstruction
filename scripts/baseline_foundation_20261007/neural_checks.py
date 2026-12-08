"""Independent VGGT/Omega input, raw prediction and export diagnostics.

Official reference loaders/models do not call p4. Small-batch predictions do not
reproduce historical all-view context or official square-loader/BA benchmarks.
"""
from __future__ import annotations
import argparse
import contextlib
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/"runs/baseline_foundation_20261007/neural"
SCENES=["Waymo-405841","DL3DV-2","Re10k-1"]
METHODS=["vggt","vggt_omega"]
import numpy as np
from PIL import Image


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(path,value):
    path=Path(path)
    if not path.resolve().is_relative_to(OUT.resolve()):raise ValueError("Isolated evidence namespace required")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def metrics(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if a.shape!=b.shape:return {'passed':False,'a_shape':list(a.shape),'b_shape':list(b.shape)}
    d=np.abs(a-b)
    return dict(max_abs=float(d.max()) if d.size else 0.,rmse=float(np.sqrt(np.mean(d*d))) if d.size else 0.,exact=bool(np.array_equal(a,b)))


def criteria():
    return dict(schema_version=1,seed=2026,views_per_model=4,affine_abs=1e-10,K_abs=1e-9,
                raw_abs=1e-5,raw_rtol=1e-5,world_abs=1e-5,world_rtol=1e-5,threshold_abs=1e-10,
                confidence_percentile=50,max_points=250000,sampling_trials=256,sampling_sigma_bound=6,
                loader_RGB_exact=True,all_cameras_preserved=True,
                basis="Float64 analytical affine/K allowance 1e-10/1e-9; fp32 model/pose geometry 1e-5 absolute+relative; exact membership, no duplicate sampling, exact cap and stored color/pose identity.",
                scope=["Original official crop518/balanced416 loaders and strict official checkpoint states",
                       "VGGT demo_colmap square1024->518 and optional BA are different protocols, not demanded equal to chosen crop loader",
                       "Official integer-centered unprojection versus exported COLMAP half-pixel K",
                       "Global50 confidence and250k cap are project protocol choices, not claimed official benchmark settings",
                       "Four TRAIN views selected using existing allocated point counts only; no held-out RGB or reference poses",
                       "Small-batch zero-contribution causes are directly measured; historical all-view causes remain UNVERIFIED without historical raw confidence/eligible counts",
                       "Reuse earlier checkpoint SHA256 only when current bytes and mtime match the original complete run receipt; no big-file rehash"])


def freeze(method):
    cfg=read(ROOT/'configs/part1.json');vendor_name='vggt' if method=='vggt' else 'vggt-omega'
    vendor=ROOT/'vendor'/vendor_name;lock=read(ROOT/'configs/vendor-lock.json')[vendor_name]
    def git(*args):return subprocess.check_output(['git','-C',str(vendor),*args],text=True,env=dict(os.environ,GIT_OPTIONAL_LOCKS='0')).strip()
    if git('rev-parse','HEAD')!=lock['commit'] or git('diff','--name-only','HEAD','--','*.py'):
        raise ValueError('Official source has changed')
    checkpoint=ROOT/cfg[method]['checkpoint'];receipt=read(checkpoint.parent/'verified.json')
    historical=[]
    for scene in SCENES:
        run=ROOT/'runs/part1'/scene/method;details=read(run/'initialization_details.json');manifest=read(run/'manifest.json')
        if details['checkpoint_sha256']!=receipt['sha256'] or details['vendor']['commit']!=lock['commit']:
            raise ValueError('Historical neural identity differs')
        if details['checkpoint_stat']!={'bytes':checkpoint.stat().st_size,'mtime_ns':checkpoint.stat().st_mtime_ns}:
            raise ValueError('Current checkpoint changed after historical hash; cannot reuse identity')
        rows=[dict(name=frame['name'],allocated_points=count) for frame,count in zip(manifest['frames'],details['point_filter']['points_per_frame'])]
        if len(rows)!=len(manifest['frames']):raise ValueError('Point allocation record mismatch')
        historical.append(dict(scene=scene,zero_names=[r['name'] for r in rows if r['allocated_points']==0],frames=len(rows),
             rows=rows,global_threshold=details['point_filter']['confidence_threshold'],point_filter=details['point_filter'],
             receipt_sha256=sha(run/'initialization_details.json'),manifest_sha256=sha(run/'manifest.json'),
             historical_zero_cause='UNVERIFIED: raw depth/confidence and pre-cap eligible counts were not retained'))
    chosen=max(historical,key=lambda r:len(r['zero_names']))
    names=[r['name'] for r in chosen['rows']];zeros=chosen['zero_names']
    selected=zeros[:2]
    positives=[r['name'] for r in chosen['rows'] if r['allocated_points']>0]
    for name in ([positives[0],positives[-1]] if positives else [])+[names[i] for i in np.linspace(0,len(names)-1,4).astype(int)]+names:
        if name not in selected:selected.append(name)
        if len(selected)==4:break
    selected.sort(key=names.index)
    run=ROOT/'runs/part1'/chosen['scene']/method;manifest=read(run/'manifest.json')
    allowed={row['name']:row['sha256'] for row in manifest['frames']}
    paths=[run/'dataset/images'/name for name in selected]
    if manifest['split']!='train' or any(sha(p)!=allowed[p.name] for p in paths):raise ValueError('Selected image provenance failed')
    package='vggt' if method=='vggt' else 'vggt_omega'
    code_paths=[vendor/package/'utils/load_fn.py',vendor/package/'utils/pose_enc.py',vendor/package/'models'/('vggt.py' if method=='vggt' else 'vggt_omega.py')]
    return dict(method=method,vendor=str(vendor),commit=lock['commit'],official_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in code_paths},
                checkpoint=str(checkpoint),checkpoint_sha256=receipt['sha256'],checkpoint_stat=details['checkpoint_stat'],
                checkpoint_hash_reused=True,checkpoint_receipt_sha256=sha(checkpoint.parent/'verified.json'),historical=historical,
                selected_scene=chosen['scene'],selected=[dict(path=str(p),name=p.name,sha256=allowed[p.name]) for p in paths])


def tensor_hash(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def loader_ops(loader,paths,kwargs):
    """Observe actual official image operations, never infer them from p4."""
    import torch
    ops=[];resize=Image.Image.resize;crop=Image.Image.crop;getitem=torch.Tensor.__getitem__;pad=torch.nn.functional.pad
    def resized(image,size,*a,**kw):
        ops.append(dict(kind='resize',before=list(image.size),after=list(size)));return resize(image,size,*a,**kw)
    def cropped(image,box,*a,**kw):
        ops.append(dict(kind='crop',box=list(box)));return crop(image,box,*a,**kw)
    def sliced(t,index):
        result=getitem(t,index)
        if t.ndim==3 and t.shape[0]==3 and isinstance(index,tuple) and len(index)==3 and all(isinstance(s,slice) for s in index) and result.shape!=t.shape:
            ops.append(dict(kind='tensor_crop',left=index[2].start or 0,top=index[1].start or 0))
        return result
    def padded(t,padding,*a,**kw):
        if t.ndim==3:ops.append(dict(kind='pad',padding=list(padding),input_hash=tensor_hash(t)))
        return pad(t,padding,*a,**kw)
    Image.Image.resize=resized;Image.Image.crop=cropped;torch.Tensor.__getitem__=sliced;torch.nn.functional.pad=padded
    try:result=loader([str(p) for p in paths],**kwargs)
    finally:Image.Image.resize=resize;Image.Image.crop=crop;torch.Tensor.__getitem__=getitem;torch.nn.functional.pad=pad
    return result,ops


def loader_check(method,paths):
    vendor=ROOT/'vendor'/('vggt' if method=='vggt' else 'vggt-omega');sys.path.insert(0,str(vendor))
    package='vggt' if method=='vggt' else 'vggt_omega'
    loader=importlib.import_module(package+'.utils.load_fn').load_and_preprocess_images
    kwargs={'mode':'crop'} if method=='vggt' else dict(mode='balanced',image_resolution=416,patch_size=16)
    indiv=[]
    for path in paths:
        tensor,ops=loader_ops(loader,[path],kwargs);a=np.eye(3)
        for operation in ops:
            b=np.eye(3)
            if operation['kind']=='resize':
                sx,sy=np.asarray(operation['after'])/np.asarray(operation['before']);b=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
            elif operation['kind']=='crop':b[:2,2]=-np.asarray(operation['box'][:2])
            elif operation['kind']=='tensor_crop':b[:2,2]=[-operation['left'],-operation['top']]
            else:raise ValueError('Unexpected single-image padding')
            a=b@a
        indiv.append(dict(tensor=tensor[0],affine=a,operations=ops))
    batch,ops=loader_ops(loader,paths,kwargs)
    padding={r['input_hash']:r['padding'] for r in ops if r['kind']=='pad'}
    refs=[]
    for item in indiv:
        h,w=item['tensor'].shape[-2:];left,right,top,bottom=padding.get(tensor_hash(item['tensor']),[0,0,0,0])
        a=item['affine'].copy();a[:2,2]+=[left,top]
        refs.append(dict(affine=a,rect=[left,top,w,h],size=[batch.shape[-1],batch.shape[-2]],operations=item['operations']))
    from p4.initialize import preprocessing_trace,restore_intrinsics
    traces=preprocessing_trace([Image.open(p).size for p in paths],method)
    rows=[]
    for ref,trace in zip(refs,traces):
        k=np.array([[431.2,0,219.7],[0,437.1,181.6],[0,0,1.]])
        expected=np.linalg.solve(ref['affine'],k);expected[:2,2]+=.5
        rows.append(dict(operations=ref['operations'],actual_affine=ref['affine'].tolist(),project_trace=trace,
                         affine=metrics(ref['affine'],trace['affine_integer_centers']),K=metrics(expected,restore_intrinsics(k,trace)),
                         valid_rect_exact=ref['rect']==trace['valid_model_rect_xywh'],shape_exact=ref['size']==trace['model_size']))
    return dict(passed=all(r['affine']['max_abs']<=1e-10 and r['K']['max_abs']<=1e-9 and r['valid_rect_exact'] and r['shape_exact'] for r in rows),rows=rows,batch_shape=list(batch.shape)),traces


def independent_filter(depth,confidence,traces):
    depth=np.asarray(depth).reshape(np.asarray(confidence).shape);valid=[]
    for d,c,t in zip(depth,confidence,traces):
        x,y,w,h=t['valid_model_rect_xywh'];mask=np.zeros(d.shape,dtype=bool);mask[y:y+h,x:x+w]=True
        mask&=(d>0)&np.isfinite(d)&np.isfinite(c);valid.append(mask)
    values=np.sort(np.concatenate([c[v] for c,v in zip(confidence,valid)]).astype(np.float64))
    at=(len(values)-1)*.5;threshold=float((1-at%1)*values[math.floor(at)]+(at%1)*values[math.ceil(at)])
    masks=[v&(c>=threshold) for v,c in zip(valid,confidence)]
    return masks,threshold


def export_check(model,filtering,traces,w2c,k,depth,confidence,rgb):
    depth=np.asarray(depth).reshape(np.asarray(confidence).shape);masks,threshold=independent_filter(depth,confidence,traces)
    points=np.stack([p.xyz for p in model.points3D.values()]);colors=np.stack([p.rgb for p in model.points3D.values()])
    cursor=0;rows=[]
    for i,(trace,count) in enumerate(zip(traces,filtering['points_per_frame'])):
        world=points[cursor:cursor+count];color=colors[cursor:cursor+count];cursor+=count
        camera_points=world@w2c[i,:3,:3].T+w2c[i,:3,3]
        xy=(camera_points@k[i].T);xy=xy[:,:2]/xy[:,2:3]
        indices=np.rint(xy).astype(np.int64);x,y=indices[:,0],indices[:,1]
        inside=bool(((x>=0)&(x<depth.shape[2])&(y>=0)&(y<depth.shape[1])).all())
        if not inside:raise ValueError('Exported points do not reproject to valid integer model pixels')
        z=depth[i,y,x];camera_reference=np.column_stack([(x-k[i,0,2])*z/k[i,0,0],(y-k[i,1,2])*z/k[i,1,1],z])
        # Independent literal OpenCV inverse: X_world = R^T (X_cam - t).
        reference=(camera_reference-w2c[i,:3,3])@w2c[i,:3,:3]
        expected_k=np.linalg.solve(np.asarray(trace['affine_integer_centers']),k[i]);expected_k[:2,2]+=.5
        expected_rgb=np.clip(np.rint(rgb[i,y,x]*255),0,255).astype(np.uint8)
        eligible=int(masks[i].sum());error=metrics(world,reference)
        expected_pose=np.eye(4);expected_pose[:3,:]=w2c[i,:3,:]
        passed=(len(set((y*depth.shape[2]+x).tolist()))==count and masks[i][y,x].all() and
                np.allclose(world,reference,atol=1e-5,rtol=1e-5) and np.array_equal(color,expected_rgb) and
                np.allclose(model.cameras[i+1].K,expected_k,atol=1e-9,rtol=0) and np.array_equal(model.images[i+1].w2c,expected_pose))
        rows.append(dict(frame=i,eligible=eligible,allocated=count,world_error=error,passed=bool(passed),
                         confidence_min=float(np.nanmin(confidence[i])),confidence_max=float(np.nanmax(confidence[i])),
                         zero_reason='global_threshold_no_eligible_pixels' if not eligible else 'cap_allocation_zero' if not count else None))
    return dict(passed=all(r['passed'] for r in rows) and abs(threshold-filtering['confidence_threshold'])<=1e-10 and
                       cursor==min(250000,sum(int(m.sum()) for m in masks)) and len(model.images)==len(traces),
                rows=rows,threshold_independent=threshold,threshold_project=filtering['confidence_threshold'],points=cursor)


def synthetic_checks():
    from p4.initialize import dense_predictions_to_model
    def fixture(n,h,w):
        depth=np.stack([np.full((h,w,1),i+1,dtype=np.float32) for i in range(n)]);conf=np.ones((n,h,w),np.float32)
        traces=[dict(source_size=[w,h],model_size=[w,h],valid_model_rect_xywh=[0,0,w,h],affine_integer_centers=np.eye(3).tolist()) for _ in range(n)]
        pose=np.tile(np.eye(4),(n,1,1));k=np.tile(np.eye(3),(n,1,1));rgb=np.zeros((n,h,w,3),np.float32)
        return traces,pose,k,depth,conf,rgb
    cases=[]
    for label,n,h,w in [('global50_zero_frame',3,8,10),('actual_250k_cap',2,300,1000)]:
        tr,p,k,d,c,r=fixture(n,h,w);c[:]=np.arange(c.size).reshape(c.shape)
        model,fil=dense_predictions_to_model([f'train{i}.png' for i in range(n)],tr,p,k,d,c,r)
        result=export_check(model,fil,tr,p,k,d,c,r)
        cases.append(dict(case=label,**result));del model
    # Independent marginal inclusion-frequency test for the uniform cap protocol.
    tr,p,k,d,c,r=fixture(2,6,6);frequency=np.zeros(72,dtype=int)
    for seed in range(256):
        model,fil=dense_predictions_to_model(['a','b'],tr,p,k,d,c,r,max_points=10,seed=seed)
        for point in model.points3D.values():
            frame=int(round(point.xyz[2]))-1;x=int(round(point.xyz[0]/point.xyz[2]));y=int(round(point.xyz[1]/point.xyz[2]));frequency[frame*36+y*6+x]+=1
    expected=256*10/72;sd=math.sqrt(256*(10/72)*(1-10/72))
    cases.append(dict(case='cap_uniform_marginals_256_seeds',passed=bool(np.all(abs(frequency-expected)<=6*sd)),frequency=frequency.tolist(),expected=expected,sigma_bound=6*sd))
    return cases


def prepare():
    if OUT.exists():raise FileExistsError('Preserve previous neural evidence')
    write(OUT/'criteria.json',criteria())
    cases=[]
    for method in METHODS:
        identity=freeze(method);paths=[Path(r['path']) for r in identity['selected']]
        check,traces=loader_check(method,paths)
        # Actual native crop boundaries need aspect-ratio fixtures beyond the current square/landscape course frames.
        fixture=[]
        for i,size in enumerate([(151,501),(501,151),(321,239)]):
            path=OUT/'synthetic_inputs'/f'{i}.png';path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                x,y=np.meshgrid(np.arange(size[0]),np.arange(size[1]));Image.fromarray(np.stack([x%256,y%256,(x+y)%256],-1).astype(np.uint8)).save(path)
            fixture.append(path)
        extra,_=loader_check(method,fixture)
        cases.append(dict(identity=identity,real_loader=check,synthetic_loader=extra,traces=traces))
    synthetic=synthetic_checks()
    result=dict(status='PASS' if all(c['real_loader']['passed'] and c['synthetic_loader']['passed'] for c in cases) and all(c['passed'] for c in synthetic) else 'FAIL',
                script_sha256=sha(__file__),project_sha256={p:sha(ROOT/p) for p in ['p4/initialize.py','p4/data.py','p4/geometry.py']},cases=cases,synthetic=synthetic)
    write(OUT/'preflight.json',result)
    print(result['status'],[(c['identity']['method'],c['identity']['selected_scene'],[r['name'] for r in c['identity']['selected']]) for c in cases])


def inference_reference(identity):
    import torch
    method=identity['method'];sys.path.insert(0,identity['vendor'])
    package='vggt' if method=='vggt' else 'vggt_omega'
    loader=importlib.import_module(package+'.utils.load_fn').load_and_preprocess_images
    paths=[r['path'] for r in identity['selected']]
    if method=='vggt':
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri as decode
        model=VGGT();images=loader(paths,mode='crop')
    else:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.pose_enc import encoding_to_camera as decode
        model=VGGTOmega();images=loader(paths,mode='balanced',image_resolution=416,patch_size=16)
    state=torch.load(identity['checkpoint'],map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);del state
    model.eval().cuda();device_images=images.cuda()
    with torch.inference_mode():
        amp=torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if method=='vggt' else contextlib.nullcontext()
        with amp:prediction=model(device_images)
        ex,k=decode(prediction['pose_enc'],device_images.shape[-2:])
    arrays=[v.detach().float().squeeze(0).cpu().numpy() for v in [ex,k,prediction['depth'],prediction['depth_conf']]]
    rgb=images.permute(0,2,3,1).numpy()
    del model,prediction,device_images,ex,k;gc.collect();torch.cuda.empty_cache()
    return arrays,rgb


def gpu(method):
    import torch
    frozen=read(OUT/'preflight.json');case=next(c for c in frozen['cases'] if c['identity']['method']==method)
    if frozen['status']!='PASS' or frozen['script_sha256']!=sha(__file__) or read(OUT/'criteria.json')!=criteria():raise ValueError('Frozen CPU preparation required')
    if any(sha(ROOT/p)!=h for p,h in frozen['project_sha256'].items()) or freeze(method)!=case['identity']:raise ValueError('Bound inputs changed')
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name(0):raise RuntimeError('Allocated A40 required')
    folder=OUT/method
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir();start=time.perf_counter();random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
    arrays,rgb=inference_reference(case['identity'])
    reference_p4_imports=[n for n in sys.modules if n=='p4' or n.startswith('p4.')]
    if reference_p4_imports:raise ValueError('Reference must run before importing project code')
    np.savez_compressed(folder/'official_raw.npz',extrinsics=arrays[0],intrinsics=arrays[1],depth=arrays[2],confidence=arrays[3],rgb=rgb)
    from p4 import initialize as project
    original_export=project.dense_predictions_to_model;original_sha=project.sha256;captured={}
    def capture(*args,**kw):
        captured['traces']=args[1];captured['arrays']=[np.asarray(a).copy() for a in args[2:6]];captured['rgb']=np.asarray(args[6]).copy()
        return original_export(*args,**kw)
    checkpoint=Path(case['identity']['checkpoint'])
    def checked_sha(path):
        if Path(path).resolve()==checkpoint.resolve():
            expected=case['identity']['checkpoint_stat']
            if {'bytes':checkpoint.stat().st_size,'mtime_ns':checkpoint.stat().st_mtime_ns}!=expected:raise ValueError('Weight stat drift')
            return case['identity']['checkpoint_sha256']
        return original_sha(path)
    project.dense_predictions_to_model=capture;project.sha256=checked_sha
    timing={}
    try:model,details=project.initialize_neural(method,[Path(r['path']) for r in case['identity']['selected']],read(ROOT/'configs/part1.json'),ROOT,timing)
    finally:project.dense_predictions_to_model=original_export;project.sha256=original_sha
    observed=captured['arrays'];raw={name:{**metrics(a,b),'passed':bool(np.allclose(a,b,atol=1e-5,rtol=1e-5))} for name,a,b in zip(['extrinsics','intrinsics','depth','confidence'],observed,arrays)}
    raw['loader_RGB']={**metrics(captured['rgb'],rgb),'passed':bool(np.array_equal(captured['rgb'],rgb))}
    export=export_check(model,details['point_filter'],case['traces'],*arrays,rgb)
    np.savez_compressed(folder/'project_raw.npz',extrinsics=observed[0],intrinsics=observed[1],depth=observed[2],confidence=observed[3],rgb=captured['rgb'])
    from p4.geometry import write_colmap_text
    write_colmap_text(folder/'export',model)
    result=dict(status='PASS' if all(r['passed'] for r in raw.values()) and export['passed'] else 'FAIL',method=method,identity=case['identity'],
                raw_comparison=raw,export=export,project_timing=timing,elapsed_seconds=time.perf_counter()-start,
                reference_p4_imports=reference_p4_imports,weight_hash_read_bypassed_only_after_stat_bound_receipt=True,scope=criteria()['scope'])
    write(folder/'summary.json',result);print(method,result['status'],export['rows'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=['prepare','gpu'],required=True);parser.add_argument('--method',choices=METHODS);args=parser.parse_args()
    if args.mode=='prepare':prepare()
    else:gpu(args.method)


if __name__=='__main__':main()
