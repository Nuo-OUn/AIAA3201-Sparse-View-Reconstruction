"""Bounded diagnostic renders of saved room models, never a repaired benchmark.

Reproduce unmodified native rendering first, then exact PLY/capture and camera
path comparisons. In-memory opacity ablations test geometry-only candidates.
Original PLY/checkpoints/images and all formal metrics remain immutable.
"""
from __future__ import annotations

from argparse import Namespace
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gs_room_outlier_geometry_20261010 import BASE, DATA, FRAME, OUT, PARAMS, PRIOR, ROOT, VENDOR, read, save, sha, source_record

ATTRS = ('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity')


def png_array(tensor):
    # Same float->uint8 convention as torchvision.utils.save_image.
    return tensor.mul(255).add_(.5).clamp_(0,255).permute(1,2,0).to('cpu',dtype=torch.uint8).numpy()


def png_save(tensor, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    array=png_array(tensor)
    Image.fromarray(array,'RGB').save(path)
    return {'path':str(path),'sha256':sha(path),'RGB_sha256':hashlib.sha256(array.tobytes()).hexdigest()}


def metric(tensor, gt):
    prediction=png_array(tensor).astype(np.float64)/255
    error=np.mean((prediction-gt)**2)
    return {'MSE_RGB_PNG':float(error),'PSNR_RGB_PNG':float(-10*np.log10(error))}


def tensor_delta(a,b):
    delta=(a-b).double()
    return {'exact_equal':bool(torch.equal(a,b)), 'max_abs':float(delta.abs().max()),
            'RMS':float(delta.square().mean().sqrt())}


def from_capture(path, GaussianModel):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    capture=payload['gaussians'];model=GaussianModel(3)
    model.active_sh_degree=capture[0]
    for idx,attr in enumerate(ATTRS,1):
        setattr(model,attr,torch.nn.Parameter(capture[idx].detach().cuda(),requires_grad=False))
    del payload,capture;gc.collect()
    return model


def main():
    global torch
    import torch
    torch.set_num_threads(4)
    start=time.monotonic()
    if os.environ.get('SLURM_JOB_PARTITION')!='debug' or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Allocated free debug job required')
    if not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name(0):
        raise RuntimeError('A40 required')
    cpu=read(OUT/'cpu/completed.json'); camera_data=read(OUT/'camera.json')
    if cpu['status']!='PASS_EXACT_CHECKPOINT_PLY_EXPORT_WITH_DESCRIPTIVE_GEOMETRY':
        raise RuntimeError('CPU serialization check required')
    if sha(OUT/'camera.json')!=cpu['camera_sha256']:
        raise RuntimeError('Camera provenance changed')
    for row in cpu['sources']:
        if sha(row['path'])!=row['sha256']:raise RuntimeError('Saved input model changed')
    if subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()!=cpu['official_commit']:
        raise RuntimeError('Official version drift')
    dirty=subprocess.check_output(['git','-C',str(VENDOR),'diff','--name-only','HEAD','--','*.py','*.cu','*.h'],text=True)
    if dirty.strip():raise RuntimeError('Pinned native source modified')
    import urllib.request
    def no_network(*args,**kwargs):raise RuntimeError('No downloads in GPU diagnostics')
    urllib.request.urlopen=no_network;urllib.request.urlretrieve=no_network;torch.hub.download_url_to_file=no_network
    criteria={'scope':'Exploratory outlier diagnosis on already inspected test frame, never a new benchmark result',
              'native_replay_png':'All RGB uint8 values exactly equal; otherwise stop and preserve failure.',
              'capture_vs_PLY':'All six GPU parameter tensors and rendered image exactly equal.',
              'native_vs_adapter_camera':'Record all transform tensors; render exact required for local equality PASS; differences stay failures.',
              'candidates':'Frozen CPU geometry-only selection, <=40 per model; no score-based point selection.',
              'ablation':'Temporary in-memory opacity=-100; save top3 by render RMS change, not PSNR. Restore exact values after each render.',
              'diagnostic_PSNR':'Descriptive only; never update formal table or pick repair using these test scores.',
              'automatic_training_or_model_export':False,'max_wall_seconds':420,
              'CPU_evidence_sha256':sha(OUT/'cpu/completed.json'),'script':source_record(Path(__file__).resolve()),
              'point_ID_lineage':'Same project point count after final density event; no cross-run official/project point-ID equivalence claimed.'}
    save(OUT/'gpu/criteria.json',criteria)
    sys.path.insert(0,str(VENDOR))
    from scene.gaussian_model import GaussianModel
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.dataset_readers import readColmapCameras
    from utils.camera_utils import loadCam
    from gaussian_renderer import render
    try:
        from diff_gaussian_rasterization import SparseGaussianAdam
        separate_sh=True
    except ImportError:
        separate_sh=False
    ext=read_extrinsics_binary(DATA/'sparse/0/images.bin')
    intr=read_intrinsics_binary(DATA/'sparse/0/cameras.bin')
    ext={k:v for k,v in ext.items() if v.name==FRAME}
    infos=readColmapCameras(ext,intr,None,str(DATA/'images_2'),'', [FRAME])
    camera=loadCam(Namespace(resolution=-1,data_device='cuda',train_test_exp=False),13,infos[0],1.,False,True)
    pipeline=Namespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False)
    background=torch.zeros(3,dtype=torch.float32,device='cuda')
    source_gt=np.asarray(Image.open(DATA/'images_2'/FRAME).convert('RGB'))
    if not np.array_equal(png_array(camera.original_image),source_gt):
        raise RuntimeError('Official camera reference pixels differ')
    gt=source_gt.astype(np.float64)/255
    def render_one(model,cam=camera):
        if time.monotonic()-start>420:raise TimeoutError('Bounded diagnostics exceeded420seconds')
        return render(cam,model,pipeline,background,separate_sh=separate_sh,use_trained_exp=False)
    model_paths={'official_30000':BASE/'official_gs_room/full/model/point_cloud/iteration_30000/point_cloud.ply',
                 'project_30000':PRIOR/'training/point_cloud/iteration_30000/point_cloud.ply',
                 'project_17165':Path(read(PRIOR/'segments/0001/receipt.json')['archive_checkpoint_path'])}
    saved_paths={'official_30000':BASE/'official_gs_room/full/model/test/ours_30000/renders/00013.png',
                 'project_30000':PRIOR/'evaluation/model/test/ours_30000/renders/00013.png'}
    all_results={}
    with torch.no_grad():
        for name,path in model_paths.items():
            folder=OUT/'gpu'/name
            model=from_capture(path,GaussianModel) if name=='project_17165' else GaussianModel(3)
            if name!='project_17165':model.load_ply(str(path))
            packet=render_one(model);base=packet['render'].detach().clone();radii=packet['radii']
            entry={'model':source_record(path),'unmodified':png_save(base,folder/'unmodified.png'),
                   'diagnostic_metric':metric(base,gt),'point_count':len(model._xyz)}
            if name in saved_paths:
                old=np.asarray(Image.open(saved_paths[name]).convert('RGB'))
                delta=png_array(base).astype(int)-old.astype(int)
                entry['saved_PNG_replay']={'RGB_exact_equal':bool(np.array_equal(png_array(base),old)),
                                           'max_channel_difference':int(np.abs(delta).max()),
                                           'different_channels':int(np.count_nonzero(delta)),
                                           'source':source_record(saved_paths[name])}
                if not entry['saved_PNG_replay']['RGB_exact_equal']:
                    save(folder/'replay_failure.json',entry)
                    raise RuntimeError('Native single-camera replay differs; no causal ablation allowed')
            if name=='project_30000':
                restored=from_capture(Path(read(PRIOR/'segments/0002/receipt.json')['archive_checkpoint_path']),GaussianModel)
                entry['capture_parameter_equal']={attr:bool(torch.equal(getattr(model,attr),getattr(restored,attr))) for attr in ATTRS}
                capture_render=render_one(restored)['render']
                entry['capture_vs_PLY_render']=tensor_delta(base,capture_render)
                if not all(entry['capture_parameter_equal'].values()) or not entry['capture_vs_PLY_render']['exact_equal']:
                    save(folder/'capture_failure.json',entry);raise RuntimeError('Capture/render serialization mismatch')
                del restored,capture_render;gc.collect();torch.cuda.empty_cache()
                # Import p4 only after the unmodified native path reproduced the
                # saved official render and capture/PLY equality was checked.
                from p4.train import build_render_camera
                k=np.array([[camera_data['fx'],0,camera.image_width/2],[0,camera_data['fy'],camera.image_height/2],[0,0,1.]])
                adapter=build_render_camera(np.asarray(camera_data['w2c']),k,camera.image_width,camera.image_height,torch)
                entry['native_vs_adapter_matrices']={key:tensor_delta(getattr(camera,key),getattr(adapter,key))
                        for key in ('world_view_transform','projection_matrix','full_proj_transform','camera_center')}
                adapter_render=render_one(model,adapter)['render']
                entry['native_vs_adapter_render']=tensor_delta(base,adapter_render)
                png_save(adapter_render,folder/'adapter_camera.png')
                del adapter_render,adapter
            ids=cpu['models'][name]['candidate_ids']
            if len(ids)>40:raise RuntimeError('Candidate budget exceeded')
            originals=model._opacity.detach().clone()
            trials=[];top=[]
            for idx in ids:
                if not 0<=idx<len(originals):raise ValueError('Candidate index outside model')
                model._opacity[idx]=-100.
                changed=render_one(model)['render']
                effect=tensor_delta(base,changed)
                trials.append({'id':idx,'native_radius':int(radii[idx]),'render_change':effect,
                               'diagnostic_metric':metric(changed,gt)})
                # Rank causal image effect, not reference quality improvement.
                top.append((effect['RMS'],idx,changed.detach().clone()))
                top.sort(key=lambda r:(-r[0],r[1]));top=top[:3]
                model._opacity[idx]=originals[idx]
            if not torch.equal(model._opacity,originals):raise RuntimeError('Ablation restoration failed')
            for rms,idx,changed in top:
                png_save(changed,folder/f'diagnostic_without_{idx}.png')
            model._opacity[ids]=-100.
            group=render_one(model)['render']
            entry['all_candidates_disabled']={'ids':ids,'render_change':tensor_delta(base,group),'diagnostic_metric':metric(group,gt),
                                              'image':png_save(group,folder/'diagnostic_without_candidates.png')}
            model._opacity.copy_(originals)
            for rms,idx,changed in top:
                model._opacity.fill_(-100.);model._opacity[idx]=originals[idx]
                isolated=render_one(model)['render']
                png_save(isolated,folder/f'diagnostic_only_{idx}.png')
                model._opacity.copy_(originals)
            entry['opacity_restored_exact']=bool(torch.equal(model._opacity,originals))
            entry['candidate_trials']=trials
            entry['most_influential_by_render_RMS']=[{'id':idx,'RMS':rms} for rms,idx,_ in top]
            save(folder/'completed.json',entry);all_results[name]=entry
            del model,packet,base,radii,originals,group,top,changed,isolated;gc.collect();torch.cuda.empty_cache()
    for row in cpu['sources']:
        if sha(row['path'])!=row['sha256']:raise RuntimeError('Original input changed during diagnosis')
    result={'status':'COMPLETE_READ_ONLY_CAUSAL_RENDER_DIAGNOSIS','job_id':os.environ['SLURM_JOB_ID'],
            'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__,'separate_SH_native_default':separate_sh,
            'wall_seconds':time.monotonic()-start,'models':all_results,'original_models_unchanged':True,
            'official_result_replacement':False,'source_versions':criteria['script'],
            'limitations':'Single inspected image/model seeds; opacity ablations are diagnostic interventions, not approved repairs or fair benchmark results.'}
    save(OUT/'gpu/completed.json',result)
    print(json.dumps({'status':result['status'],'wall_seconds':result['wall_seconds'],
                      'largest_effect':{k:v['most_influential_by_render_RMS'] for k,v in all_results.items()}}))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        failure=OUT/'gpu/failure.json'
        if not failure.exists():save(failure,{'type':type(exc).__name__,'message':str(exc),'automatic_retry':False})
        raise
