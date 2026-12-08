"""Saved-model camera-layout and fixed-floater visibility diagnosis, no training.

Checks every frozen room camera, not just the known bad test image. The previous
exact-comparison FAIL is retained. Layout interventions are diagnostic only.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timedelta, timezone
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gs_room_outlier_geometry_20261010 import BASE, DATA, OUT as OLD, PRIOR, ROOT, VENDOR, read, save, sha, source_record
OUT=BASE/'followthrough_20261009/room_outlier_scope_20261011'
IDS=[518799,204168,232634]
SH=ROOT/'scripts/baseline_foundation_20261007/gs_room_outlier_scope_20261011.sh'


def memberships(train,test,available):
    if len(train)!=272 or len(test)!=39 or len(set(train))!=272 or len(set(test))!=39:
        raise ValueError('Expected exact272/39unique frame scope')
    if set(train)&set(test) or set(train)|set(test)!=set(available) or len(available)!=311:
        raise ValueError('Missing, overlapping or extra camera')
    return {name:'train' if name in set(train) else 'test' for name in sorted(available)}


def prepare():
    previous=read(OLD/'gpu/completed.json')
    if previous['status']!='COMPLETE_READ_ONLY_CAUSAL_RENDER_DIAGNOSIS' or not previous['original_models_unchanged']:
        raise RuntimeError('Completed immutable first diagnostic required')
    if previous['models']['project_30000']['most_influential_by_render_RMS'][0]['id']!=IDS[0]:
        raise RuntimeError('Candidate source does not match reviewed finding')
    frozen=read(PRIOR/'criteria.json')
    plan={'scope':'311 existing room cameras, project30000 saved PLY, no update to any official/project result table',
          'created_beijing':datetime.now(timezone(timedelta(hours=8))).isoformat(),
          'train_names':frozen['train_names'],'test_names':frozen['test_names'],'fixed_ablation_ids':IDS,
          'point_selection':'Frozen from prior geometry-selected diagnostic; largest3 image effects, not PSNR optimization.',
          'model':previous['models']['project_30000']['model'],
          'prior_result_sha256':sha(OLD/'gpu/completed.json'),'prior_criteria_sha256':sha(PRIOR/'criteria.json'),
          'frozen_source':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),SH,ROOT/'p4/train.py',ROOT/'p4/geometry.py']},
          'criteria':{'native_test_PNG_replay':'All39RGBarrays exactly equal to already saved native results.',
             'original_camera_exact_check':'No tolerance; retained strict FAIL if any tensor/render differs.',
             'layout_intervention':'Retain identical matrix values, copy native tensor strides, recompute inverse: exact native center required.',
             'center_only_intervention':'Replace only adapter.camera_center with native center: exact native rendered pixels required.',
             'floater_intervention':'Disable exactly3fixed points in memory, restore opacity exactly each frame; no model export.',
             'scope_effect':'Per-frame RMS, max, fraction pixels changed by >=1/255; descriptive, no acceptance threshold.',
             'formal_score_change':False,'training':False,'download':False,
             'no_inference':'No claim of full optimizer equivalence or universal method failure.'},
          'budget':{'paid_CNY':0,'GPU_wall_minutes':8,'script_bound_seconds':420,'automatic_retry':False,
                    'expected_compute_minutes':[1,3],'expected_export_minutes':[0,1],'new_training':False}}
    save(OUT/'criteria.json',plan)
    return plan


def submit():
    plan=prepare()
    folder=OUT/'submission';save(folder/'claim.json',{'automatic_retry':False,'criteria_sha256':sha(OUT/'criteria.json')})
    sys.path.insert(0,str(ROOT/'scripts'))
    import submit_job as shared
    import submit_gs_room_debug_20261010 as queue_guard
    if sha(Path(queue_guard.__file__))!='b50b7b0753d06fc2cc1e5b4adb38fd61a28a5868e2894498cc4a0386b826fa07':
        raise RuntimeError('Previously tested queue capacity guard changed')
    shared.preflight_debug=queue_guard.adapt_preflight(shared)
    scheduling=ROOT.parent/'EXPERIMENT_SCHEDULING.md'
    save(folder/'preflight.json',{'jobs':shared.current_jobs(),'storage':shared.storage_preflight(),
         'debug_QOS':shared.query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
         'scheduling_sha256':sha(scheduling),'scheduling':scheduling.read_text(),
         'daily_CNY_limit':15,'new_reserved_CNY':0})
    cmd=['--stage','bf_room_scope_1011','--time','00:08:00','--cpus','4','--mem','16G','--queue-wait-minutes','1440',
         '--','bash',str(SH.relative_to(ROOT))]
    save(folder/'command.json',cmd);buffer=io.StringIO()
    with contextlib.redirect_stdout(buffer):code=shared.main(cmd)
    save(folder/'process.json',{'returncode':code,'stdout':buffer.getvalue()})
    print(buffer.getvalue(),end='')
    if code:raise SystemExit(code)
    result=json.loads(buffer.getvalue());save(folder/'submission.json',result)
    now=datetime.now(timezone(timedelta(hours=8)))
    save(folder/'forecast.json',{'job_id':result['job_id'],'submitted_beijing':now.isoformat(),
         'queue_wait':'UNKNOWN; live scheduler enforces quotas. No unrelated job cancellation.',
         'dependency_wait':0,'compute_minutes':[1,3],'export_minutes':[0,1],'hard_wall_minutes':8,
         'immediate_start_finish_beijing':[(now+timedelta(minutes=1)).isoformat(),(now+timedelta(minutes=4)).isoformat()],
         'basis':'Prior93candidate renders plus loading/hashes took36allocated seconds;311camera/four-render loop conservatively1-3min.',
         'remaining_scope':'No full retraining scheduled. This job only completes the saved-model camera/visibility diagnostic.'})


def gpu():
    import torch
    from PIL import Image
    start=time.monotonic();torch.set_num_threads(4)
    if os.environ.get('SLURM_JOB_PARTITION')!='debug' or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Free debug GPU allocation required')
    if not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name(0):raise RuntimeError('A40 required')
    plan=read(OUT/'criteria.json')
    for relative,digest in plan['frozen_source'].items():
        if sha(ROOT/relative)!=digest:raise RuntimeError('Prepared source drift: '+relative)
    if sha(OLD/'gpu/completed.json')!=plan['prior_result_sha256'] or sha(plan['model']['path'])!=plan['model']['sha256']:
        raise RuntimeError('Saved input changed')
    commit=subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()
    if commit!='54c035f7834b564019656c3e3fcc3646292f727d':raise RuntimeError('Official commit changed')
    if subprocess.check_output(['git','-C',str(VENDOR),'diff','--name-only','HEAD','--','*.py','*.cu','*.h'],text=True).strip():
        raise RuntimeError('Official source modified')
    import urllib.request
    def offline(*a,**k):raise RuntimeError('GPU diagnosis never downloads')
    urllib.request.urlopen=offline;urllib.request.urlretrieve=offline;torch.hub.download_url_to_file=offline
    sys.path.insert(0,str(VENDOR))
    from scene.colmap_loader import read_extrinsics_binary,read_intrinsics_binary
    from scene.dataset_readers import readColmapCameras
    from utils.camera_utils import loadCam
    from gaussian_renderer import GaussianModel,render
    from p4.train import build_render_camera
    ext=read_extrinsics_binary(DATA/'sparse/0/images.bin');intr=read_intrinsics_binary(DATA/'sparse/0/cameras.bin')
    by_name={e.name:e for e in ext.values()}
    split=memberships(plan['train_names'],plan['test_names'],list(by_name))
    infos=readColmapCameras(ext,intr,None,str(DATA/'images_2'),'',plan['test_names'])
    infos=sorted(infos,key=lambda v:v.image_name)
    model=GaussianModel(3);model.load_ply(plan['model']['path'])
    original_opacity=model._opacity.detach().clone()
    pipe=argparse.Namespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False)
    args=argparse.Namespace(resolution=-1,data_device='cuda',train_test_exp=False)
    background=torch.zeros(3,device='cuda',dtype=torch.float32)
    try:
        from diff_gaussian_rasterization import SparseGaussianAdam
        separate_sh=True
    except ImportError:separate_sh=False
    def frame_render(cam):
        if time.monotonic()-start>plan['budget']['script_bound_seconds']:raise TimeoutError('420second bound reached')
        return render(cam,model,pipe,background,separate_sh=separate_sh,use_trained_exp=False)
    def compare(a,b):
        d=(a-b).double()
        return {'equal':bool(torch.equal(a,b)),'max_abs':float(d.abs().max()),'RMS':float(d.square().mean().sqrt())}
    def png(a):return a.mul(255).add_(.5).clamp_(0,255).permute(1,2,0).to('cpu',dtype=torch.uint8).numpy()
    rows=[]
    with torch.no_grad():
        for index,info in enumerate(infos):
            cam=loadCam(args,index,info,1.,False,info.is_test)
            im=by_name[info.image_name];ic=intr[im.camera_id]
            if ic.model!='PINHOLE':raise ValueError('FrozenPINHOLE required')
            w2c=np.eye(4);w2c[:3,:3]=im.qvec2rotmat();w2c[:3,3]=im.tvec
            k=np.array([[ic.params[0]*cam.image_width/ic.width,0,cam.image_width/2],
                        [0,ic.params[1]*cam.image_height/ic.height,cam.image_height/2],[0,0,1.]])
            adapter=build_render_camera(w2c,k,cam.image_width,cam.image_height,torch)
            packet=frame_render(cam);native=packet['render']
            adaptive=frame_render(adapter)['render']
            row={'name':info.image_name,'split':split[info.image_name],
                 'matrix_comparisons':{key:compare(getattr(cam,key),getattr(adapter,key)) for key in
                                      ('world_view_transform','projection_matrix','full_proj_transform','camera_center')},
                 'native_stride':list(cam.world_view_transform.stride()),'adapter_stride':list(adapter.world_view_transform.stride()),
                 'original_render':compare(native,adaptive),'native_visible_radius_for_fixed_ids':[int(packet['radii'][j]) for j in IDS]}
            # Change tensor strides only, keeping all fp32 matrix entries exact.
            native_layout=adapter.world_view_transform.T.contiguous().T
            row['layout_preserves_matrix_values']=bool(torch.equal(native_layout,adapter.world_view_transform))
            layout_center=native_layout.inverse()[3,:3]
            row['layout_center_vs_native']=compare(layout_center,cam.camera_center)
            # Independent fp64 algebra reports solve residuals, without moving
            # the prior zero-tolerance criterion or changing production code.
            for label,center in [('native',cam.camera_center),('adapter',adapter.camera_center)]:
                c=center.cpu().double().numpy();w=cam.world_view_transform.T.cpu().double().numpy()
                row[label+'_camera_center_equation_residual_Linf']=float(np.max(np.abs(w[:3,:3]@c+w[:3,3])))
            adapter.camera_center=cam.camera_center
            centered=frame_render(adapter)['render']
            row['center_only_render']=compare(native,centered)
            if info.is_test:
                png_index=plan['test_names'].index(info.image_name)
                old=PRIOR/'evaluation/model/test/ours_30000/renders'/f'{png_index:05d}.png'
                previous=np.asarray(Image.open(old).convert('RGB'))
                row['saved_test_PNG_exact']=bool(np.array_equal(png(native),previous))
                row['saved_test_PNG_sha256']=sha(old)
            model._opacity[IDS]=-100.
            removed=frame_render(cam)['render']
            row['fixed3_opacity_ablation']=compare(native,removed)
            row['fixed3_changed_pixels_over_1LSB_fraction']=float(((native-removed).abs().amax(dim=0)>=1/255).float().mean())
            model._opacity.copy_(original_opacity)
            if not torch.equal(model._opacity,original_opacity):raise RuntimeError('Opacity restoration failed')
            rows.append(row)
            if (index+1)%50==0:print(json.dumps({'checked':index+1,'elapsed_seconds':time.monotonic()-start}),flush=True)
            del cam,adapter,packet,native,adaptive,centered,removed
    summaries={}
    for label in ['train','test']:
        subset=[r for r in rows if r['split']==label]
        summaries[label]={'frames':len(subset),
            'strict_original_render_exact_frames':sum(r['original_render']['equal'] for r in subset),
            'max_original_render_abs':max(r['original_render']['max_abs'] for r in subset),
            'max_original_render_RMS':max(r['original_render']['RMS'] for r in subset),
            'layout_center_exact_frames':sum(r['layout_center_vs_native']['equal'] for r in subset),
            'center_only_render_exact_frames':sum(r['center_only_render']['equal'] for r in subset),
            'matrix_exact_counts':{key:sum(r['matrix_comparisons'][key]['equal'] for r in subset) for key in rows[0]['matrix_comparisons']},
            'ablation_RMS_quantiles_0_50_90_99_100':np.quantile([r['fixed3_opacity_ablation']['RMS'] for r in subset],[0,.5,.9,.99,1]).tolist(),
            'largest_fixed3_effects':sorted([{'name':r['name'],'RMS':r['fixed3_opacity_ablation']['RMS'],
                           'changed_pixels_over_1LSB_fraction':r['fixed3_changed_pixels_over_1LSB_fraction'],
                           'native_radii':r['native_visible_radius_for_fixed_ids']} for r in subset],key=lambda v:-v['RMS'])[:5]}
    if sha(plan['model']['path'])!=plan['model']['sha256']:raise RuntimeError('Original PLY changed')
    save(OUT/'frames.json',rows)
    result={'status':'COMPLETED_CAMERA_AND_FIXED_POINT_DIAGNOSIS','job_id':os.environ['SLURM_JOB_ID'],
            'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__,'official_commit':commit,
            'criteria_sha256':sha(OUT/'criteria.json'),'frames_sha256':sha(OUT/'frames.json'),
            'wall_seconds':time.monotonic()-start,'summary':summaries,
            'saved_test_PNG_exact_count':sum(r.get('saved_test_PNG_exact',False) for r in rows),
            'all_matrix_layout_values_preserved':all(r['layout_preserves_matrix_values'] for r in rows),
            'original_model_unchanged':True,'formal_tables_changed':False,
            'prior_exact_FAIL_retained':True,'no_training':True}
    save(OUT/'completed.json',result);print(json.dumps(result))


class ScopeTests(unittest.TestCase):
    def test_exact_membership(self):
        a=[f'a{i}' for i in range(272)];b=[f'b{i}' for i in range(39)]
        v=memberships(a,b,a+b);self.assertEqual(sum(x=='test' for x in v.values()),39)
    def test_duplicate_rejected(self):
        a=[f'a{i}' for i in range(272)];b=[f'b{i}' for i in range(39)];b[-1]=b[0]
        with self.assertRaises(ValueError):memberships(a,b,a+b)
    def test_missing_or_extra_camera_rejected(self):
        a=[f'a{i}' for i in range(272)];b=[f'b{i}' for i in range(39)]
        with self.assertRaises(ValueError):memberships(a,b,(a+b)[:-1]+['extra'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['submit','gpu','selftest']);arg=parser.parse_args()
    if arg.mode=='selftest':unittest.main(argv=[sys.argv[0]])
    elif arg.mode=='submit':submit()
    else:
        try:gpu()
        except Exception as exc:
            if not (OUT/'failure.json').exists():save(OUT/'failure.json',{'type':type(exc).__name__,'message':str(exc),'automatic_retry':False})
            raise
