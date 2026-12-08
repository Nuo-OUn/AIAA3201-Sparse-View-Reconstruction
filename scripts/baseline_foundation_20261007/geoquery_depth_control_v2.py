"""Frozen train-only DA3 depth and single-factor GeoQuery inference diagnostic.

No benchmark equivalence is claimed. Native DA3 pose-conditioned inference is
one explicitly declared depth alternative; GeoQuery does not specify its own
precomputed-depth production pipeline. Existing artifacts remain read-only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'runs/baseline_foundation_20261007/geoquery_depth_control_v2'
SCENES = ('Waymo-405841', 'DL3DV-2', 'Re10k-1')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def metric_metadata(value, field_present):
    """Record native metadata without coercing missing Addict Dicts to bool/int."""
    from collections.abc import Mapping
    def serializable(item):
        if item is None or isinstance(item, (str, bool, int, float)):
            return item
        if isinstance(item, Mapping):
            return {str(k): serializable(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [serializable(v) for v in item]
        return {'unserialized_type': type(item).__module__ + '.' + type(item).__name__}
    return {'field_present_in_raw_output': field_present,
            'native_type': type(value).__module__ + '.' + type(value).__name__,
            'raw_value': serializable(value),
            'metric_interpretation': 'DECLARED_BOOLEAN' if field_present and isinstance(value, bool) else 'UNVERIFIED',
            'physical_scale_claim': 'None; aligned depth uses estimated training-camera units'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def homogeneous(x):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-2:] == (4, 4):
        return x
    out = np.broadcast_to(np.eye(4), (*x.shape[:-2], 4, 4)).copy()
    out[..., :3, :] = x
    return out


def independent_sim3(source, target):
    """Least squares source -> target, independent of project and evo code."""
    import numpy as np
    source, target = np.asarray(source, float), np.asarray(target, float)
    x, y = source-source.mean(0), target-target.mean(0)
    u, singular, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.ones(3); sign[-1] = np.sign(np.linalg.det(u @ vt))
    rotation = (u * sign) @ vt
    scale = float((singular * sign).sum() / np.square(x).sum() * len(x))
    translation = target.mean(0) - scale * rotation @ source.mean(0)
    return rotation, translation, scale


def remap_depth(depth, source_k, target_k, width, height):
    """Camera-z does not scale when changing K at the same camera pose."""
    import numpy as np
    import cv2
    yy, xx = np.indices((height, width), dtype=np.float64)
    pixels = np.stack([xx, yy, np.ones_like(xx)], -1)
    ray = pixels @ np.linalg.inv(target_k).T
    source = ray @ source_k.T
    u, v = source[..., 0] / source[..., 2], source[..., 1] / source[..., 2]
    inside = (u >= 0) & (v >= 0) & (u <= depth.shape[1]-1) & (v <= depth.shape[0]-1)
    valid = np.isfinite(depth) & (depth > 0)
    # Conservative bilinear support; invalid native pixels are never filled.
    support = cv2.remap(valid.astype(np.float32), u.astype('float32'), v.astype('float32'), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    values = cv2.remap(np.where(valid, depth, 0).astype('float32'), u.astype('float32'), v.astype('float32'),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    keep = inside & (support >= 1-1e-6)
    values[~keep] = 0
    return values, keep


def prepare():
    import numpy as np
    import torch
    from PIL import Image
    import depth_anything_3.api as api
    from depth_anything_3.utils.io.input_processor import InputProcessor
    from depth_anything_3.specs import Prediction
    import depth_anything_3.utils.pose_align as alignment
    import depth_anything_3.utils.io.input_processor as native_input
    import depth_anything_3.utils.geometry as native_geometry
    files = [Path(__file__), ROOT / 'scripts/baseline_foundation_20261007/geoquery_depth_control_v2_run.sh',
             Path(api.__file__), Path(alignment.__file__), Path(native_input.__file__), Path(native_geometry.__file__),
             ROOT / 'vendor/part2-da3/src/depth_anything_3/utils/io/input_processor.py',
             ROOT / 'vendor/part2-da3/src/depth_anything_3/utils/geometry.py',
             ROOT / 'vendor/geoquery/src/model.py', ROOT / 'p4/part3/views.py',
             ROOT / 'weights/i3dgs/da3-base/config.json', ROOT / 'weights/i3dgs/da3-base/model.safetensors']
    processor = InputProcessor()
    cases = []
    for scene in SCENES:
        folder = ROOT / 'runs/part3' / scene / 'seed2026/C1/R1/rendering'
        rendered = folder / 'rendered.json'; manifest = read(rendered)
        view = manifest['views'][0]; ref = view['reference_views'][0 if view['fraction'] <= .5 else 1]
        dataset = ROOT / 'runs/part2' / scene / 'sparse/dataset'
        dm = read(dataset / 'manifest.json')
        if dm['reference_poses_used'] or dm['setting'] != 'sparse' or dm['split'] != 'train':
            raise ValueError('Not an isolated sparse train bridge')
        camera_path = ROOT / 'runs/part3' / scene / 'seed2026/R0/cameras.json'
        cameras = sorted(read(camera_path), key=lambda c: c['img_name'])
        frames = {f['name']: f for f in dm['frames']}
        if set(c['img_name'] for c in cameras) != set(dm['registered_names']):
            raise ValueError('Saved training cameras do not match registered bridge')
        train = []
        for c in cameras:
            name = c['img_name']; path = dataset / 'images' / name
            if frames[name]['split'] != 'train' or sha(path) != frames[name]['sha256']:
                raise ValueError('Train membership or image identity mismatch')
            pose = np.eye(4); pose[:3, :3] = c['rotation']; pose[:3, 3] = c['position']
            k = np.asarray(c['K'], np.float32); k[:2, 2] -= .5
            image, size, processed_k, _ = processor._process_one(str(path), None, k.copy(),
                                              process_res=504, process_res_method='upper_bound_resize')
            h, w = size; expected = np.diag([w/c['width'], h/c['height'], 1]) @ k
            if not np.allclose(processed_k, expected, atol=4*np.finfo(np.float32).eps*abs(expected).max(), rtol=0):
                raise ValueError('Native preprocessing K disagrees with independent row scaling')
            train.append({'name': name, 'path': str(path.relative_to(ROOT)), 'sha256': sha(path),
                          'w2c': np.linalg.inv(pose).tolist(), 'integer_K': k.tolist(),
                          'processed_integer_K': processed_k.tolist(), 'processed_hw': [h, w]})
            files.append(path)
        selected = next(c for c in train if c['name'] == ref['name'])
        if np.max(np.abs(np.asarray(selected['w2c']) - ref['w2c'])) > 1e-10:
            raise ValueError('Saved R0 reference pose mismatch')
        centers = np.linalg.inv(np.asarray([x['w2c'] for x in train]))[:, :3, 3]
        singular = np.linalg.svd(centers-centers.mean(0), compute_uv=False)
        backends = ROOT / 'runs/baseline_foundation_20261007/geoquery_gsplat/renderer_gpu_v1'
        pair = [backends / (scene+'_'+kind+'.png') for kind in ('graphdeco', 'gsplat')]
        files += [rendered, camera_path, dataset/'manifest.json', folder/view['rgb'],
                  folder/(ref['prefix']+'.png'), folder/(ref['prefix']+'_depth.npy'), *pair]
        cases.append({'scene': scene, 'rendering': str(folder.relative_to(ROOT)), 'view': view,
                      'reference': ref, 'registered_train_inputs': train,
                      'input_count': len(train), 'original_sparse_input_count': len(dm['input_names']),
                      'scale_units': 'estimated i3dgs/GS scene units, not metres',
                      'train_center_singular_values': singular.tolist(),
                      'train_center_rank_ratio_s2_s1': float(singular[1]/singular[0]),
                      'backend_RGB': {kind: str(path.relative_to(ROOT)) for kind, path in zip(('graphdeco','gsplat'),pair)}})
    # Independent synthetic scale truth through the actual native align method.
    centers = np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,3]], float)
    ex = np.repeat(np.eye(4)[None], 4, 0); ex[:, :3, 3] = -centers
    raw = ex.copy(); raw[:, :3, 3] *= 2.7
    pred = Prediction(depth=np.full((4,8,8), 5.4, dtype=np.float32), is_metric=0,
                      extrinsics=raw[:,:3].copy(), intrinsics=np.repeat(np.eye(3)[None],4,0))
    got = api.DepthAnything3._align_to_input_extrinsics_intrinsics(None, torch.from_numpy(ex),
             torch.from_numpy(np.repeat(np.eye(3)[None],4,0)), pred, True)
    scale_error = float(np.max(abs(got.depth-2)))
    # Reprojection and invalid support check independent of native depth network.
    k = np.array([[20.,0,4],[0,20,4],[0,0,1]])
    z = np.full((8,8),3.,np.float32); z[2,3] = 0
    restored, mask = remap_depth(z, k, k, 8, 8)
    if scale_error > 1e-6 or not np.array_equal(restored,z) or mask[2,3]:
        raise ValueError('Synthetic scale/remap check failed')
    criteria = {'scope': 'Three fixed first R1 queries, DA3 pose-conditioned sparse registered TRAIN RGB only; depth sensitivity, not a proposed formal protocol',
      'selection': 'all registered sparse R0 cameras; no test RGB, reference poses, or test-score selection',
      'native_DA3': {'weights': 'official cached DA3-BASE', 'process_res':504,'process_res_method':'upper_bound_resize',
        'input_intrinsics_dtype':'float32 in CPU preflight and GPU native inference; independent exact row scaling checked within four float32 epsilons',
        'input_extrinsics':'estimated w2c, conditioned', 'input_intrinsics':'boundary K minus .5 principal point -> integer-center K',
        'align_to_input_ext_scale':True, 'RANSAC':'native API default for N>=10, random_state=42', 'ref_view_strategy':'saddle_balanced',
        'depth_type':'camera-z per native unproject, not ray distance', 'invalid_policy':'nonfinite/nonpositive and incomplete bilinear support stay invalid (zero)',
        'resampling':'ray correspondence K_processed @ inv(K_GeoQuery_integer), same reference pose, no z scaling from resize',
        'scale':'native alignment maps input camera centers to predicted centers; divide raw depth by that scale; independent SVD verifies each internal fit'},
      'predeclared_numeric_gates': {'independent_scale_relative_error':1e-5, 'depth_scale_max_relative_error':2e-6,
        'final_extrinsics_max_abs':1e-6, 'final_intrinsics_max_abs':1e-5, 'ray_reprojection_pixels':1e-3,
        'rank_ratio_min':1e-6, 'rationale':'float32 camera/depth arithmetic and numeric rank guard, not depth accuracy or image-score acceptance'},
      'scale_quality':'alignment residuals and rank reported; finite scale does not establish accurate reference depth',
      'variants':['base','base_repeat','backend_only','depth_only'],
      'factor_controls':'same reference RGB, K/c2w, prompt, seed12026; backend_only changes target RGB only, depth_only changes reference depth only',
      'output_difference_acceptance':None, 'output_interpretation':'descriptive differences vs base and native repeat floor, never require DA3 to improve an image',
      'budget':'expected 2–5 GPU minutes total, 5 min Slurm hard limit; separate P2 DA3 and GeoQuery processes, no training or download',
      'official_benchmark_reproduction':'UNVERIFIED; official example depth source recipe and ground-truth reference data unavailable',
      'source_and_input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in dict.fromkeys(files)}, 'cases':cases}
    save(OUT/'criteria.json',criteria)
    save(OUT/'cpu_precheck.json',{'status':'PASS','synthetic_scale_depth_max_abs':scale_error,
         'identity_depth_remap_exact':True,'invalid_support_preserved':True,'case_counts':[x['input_count'] for x in cases],
         'all_input_RGB_train':True,'dependencies_changed':False,'new_downloads':False,
         'native_import_path':str(api.__file__),'criteria_sha256':sha(OUT/'criteria.json')})
    return {'status':'PREPARED','counts':[x['input_count'] for x in cases]}


def verify():
    c = read(OUT/'criteria.json')
    for rel, expected in c['source_and_input_sha256'].items():
        if sha(ROOT/rel) != expected:
            raise ValueError('Frozen input/source changed: '+rel)
    return c


def extract_depth():
    import numpy as np
    import torch
    import depth_anything_3.api as api
    import depth_anything_3.utils.pose_align as alignment
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Allocated GPU required')
    criteria=verify(); destination=OUT/'depth_gpu_v1'; destination.mkdir(exist_ok=False)
    start=time.monotonic(); model=api.DepthAnything3.from_pretrained(str(ROOT/'weights/i3dgs/da3-base'), local_files_only=True).cuda().eval()
    rows=[]
    for case in criteria['cases']:
        folder=destination/case['scene'];folder.mkdir()
        train=case['registered_train_inputs']; ex=np.asarray([x['w2c'] for x in train],np.float32); k=np.asarray([x['integer_K'] for x in train],np.float32)
        captured={}; fit_checks=[]; native_fit=alignment._umeyama_sim3_from_paths; native_convert=model._convert_to_prediction
        def observe_fit(reference, estimated):
            result=native_fit(reference,estimated)
            r,t,s=independent_sim3(estimated[:,:3,3],reference[:,:3,3])
            fit_checks.append({'count':len(reference),'native_scale':float(result[2]),'independent_scale':s,
                               'scale_relative_error':float(abs(s-result[2])/max(abs(s),1e-30))})
            return result
        def observe_convert(raw):
            metric_field_present = 'is_metric' in raw
            pred=native_convert(raw)
            captured.update(depth=pred.depth.copy(),extrinsics=pred.extrinsics.copy(),intrinsics=pred.intrinsics.copy(),
                            is_metric=metric_metadata(pred.is_metric, metric_field_present))
            return pred
        native_align=api.align_poses_umeyama
        def observe_align(*args,**kwargs):
            result=native_align(*args,**kwargs); captured['alignment_scale']=float(result[2]);return result
        model._convert_to_prediction=observe_convert;alignment._umeyama_sim3_from_paths=observe_fit;api.align_poses_umeyama=observe_align
        try:
            prediction=model.inference([str(ROOT/x['path']) for x in train],extrinsics=ex.copy(),intrinsics=k.copy(),
                align_to_input_ext_scale=True,process_res=504,process_res_method='upper_bound_resize',export_dir=None)
        finally:
            model._convert_to_prediction=native_convert;alignment._umeyama_sim3_from_paths=native_fit;api.align_poses_umeyama=native_align
        index=next(i for i,x in enumerate(train) if x['name']==case['reference']['name'])
        scale=captured['alignment_scale'];expected_depth=captured['depth']/scale
        target_k=np.asarray(case['view']['K'],float);target_k[:2,2]-=.5
        depth,valid=remap_depth(prediction.depth[index],prediction.intrinsics[index],target_k,case['view']['width'],case['view']['height'])
        # Keep geometric reference-image support from the original saved input.
        source_folder=ROOT/case['rendering'];gs=np.load(source_folder/(case['reference']['prefix']+'_depth.npy'))
        # GS zeros also include opacity holes; do not use them as a substitute for image support.
        source_k=np.asarray(train[index]['integer_K']); h,w=case['view']['height'],case['view']['width']
        yy,xx=np.indices((h,w));p=np.stack([xx,yy,np.ones_like(xx)],-1);rays=p@np.linalg.inv(target_k).T
        src=rays@source_k.T
        from PIL import Image
        sw,sh=Image.open(ROOT/train[index]['path']).size
        support=(src[...,0]>=0)&(src[...,0]<=sw-1)&(src[...,1]>=0)&(src[...,1]<=sh-1)
        valid &= support;depth[~valid]=0
        back=rays@np.asarray(prediction.intrinsics[index]).T
        recovered=(back@np.linalg.inv(prediction.intrinsics[index]).T)@target_k.T
        reproj=float(np.max(abs(recovered[...,:2]/recovered[...,2:]-p[...,:2])))
        depth_error=float(np.max(abs(prediction.depth-expected_depth)/np.maximum(abs(expected_depth),1e-10)))
        k_error=float(np.max(abs(prediction.intrinsics-np.asarray([x['processed_integer_K'] for x in train]))))
        ex_error=float(np.max(abs(prediction.extrinsics-ex[:,:3])))
        raw_centers=np.linalg.inv(homogeneous(captured['extrinsics']))[:,:3,3];input_centers=np.linalg.inv(ex)[:,:3,3]
        rr,tt,ss=independent_sim3(input_centers,raw_centers)
        residual=np.linalg.norm((ss*(input_centers@rr.T)+tt)-raw_centers,axis=1)
        gates={'scale_positive_finite':bool(np.isfinite(scale) and scale>0),
               'independent_internal_scale_fits':bool(fit_checks and max(x['scale_relative_error'] for x in fit_checks)<1e-5),
               'native_scale_application':depth_error<=2e-6,'returned_input_extrinsics':ex_error<=1e-6,
               'processed_intrinsics':k_error<=1e-5,'ray_reprojection':reproj<=1e-3,
               'input_centers_rank':case['train_center_rank_ratio_s2_s1']>=1e-6,
               'output_finite_nonnegative':bool(np.isfinite(depth).all() and (depth>=0).all()),'nonempty_depth':bool(valid.any())}
        np.savez_compressed(folder/'native_prediction.npz',raw_depth=captured['depth'],raw_extrinsics=captured['extrinsics'],raw_intrinsics=captured['intrinsics'],
                            aligned_depth=prediction.depth,aligned_extrinsics=prediction.extrinsics,aligned_intrinsics=prediction.intrinsics)
        np.save(folder/'reference_depth.npy',depth,allow_pickle=False);np.save(folder/'valid_mask.npy',valid,allow_pickle=False)
        common=valid & np.isfinite(gs) & (gs>0)
        row={'scene':case['scene'],'status':'PASS' if all(gates.values()) else 'UNVERIFIED','gates':gates,'fit_checks':fit_checks,
             'native_scale_input_to_prediction':scale,'input_count':len(train),'native_is_metric':captured['is_metric'],
             'native_depth_scale_max_relative_error':depth_error,'extrinsics_max_abs':ex_error,'intrinsics_max_abs':k_error,'ray_reprojection_pixels':reproj,
             'unrobust_train_center_alignment_residual_mean_raw_units':float(residual.mean()),
             'scale_quality':'UNVERIFIED without depth ground truth; residual reports consistency only',
             'depth_valid_fraction':float(valid.mean()),'native_nonpositive_or_nonfinite':int((~(np.isfinite(prediction.depth)&(prediction.depth>0))).sum()),
             'DA3_over_GS_depth_ratio_quantiles':np.quantile(depth[common]/gs[common],[.05,.5,.95]).tolist() if common.any() else None,
             'depth_sha256':sha(folder/'reference_depth.npy'),'parent_criteria_sha256':sha(OUT/'criteria.json')}
        save(folder/'summary.json',row);rows.append(row)
    save(destination/'summary.json',{'status':'PASS' if all(x['status']=='PASS' for x in rows) else 'UNVERIFIED','cases':rows,
         'wall_seconds':time.monotonic()-start,'slurm_job_id':os.environ['SLURM_JOB_ID'],'claim':'coordinate/scale/interface only; no depth accuracy or official GeoQuery reproduction claim'})
    return {'status':'DEPTH_FINISHED','seconds':time.monotonic()-start}


def generate():
    import numpy as np
    from PIL import Image
    import torch
    from p4.part3 import config
    from p4.part3.views import load_geoquery,verify_assets
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Allocated GPU required')
    criteria=read(OUT/'criteria.json');dest=OUT/'inference_gpu_v1';dest.mkdir(exist_ok=False)
    begin=time.monotonic();cfg=config();root,digest=verify_assets();model=load_geoquery(cfg,root);rows=[]
    for case in criteria['cases']:
        scene=case['scene'];out=dest/scene;out.mkdir();folder=ROOT/case['rendering'];view=case['view'];ref=case['reference']
        reference=Image.open(folder/(ref['prefix']+'.png')).convert('RGB');gs=np.load(folder/(ref['prefix']+'_depth.npy')).astype(np.float32)
        targets={k:Image.open(ROOT/p).convert('RGB') for k,p in case['backend_RGB'].items()}
        k=np.asarray(view['K'],np.float32);k[:2,2]-=.5
        refpose=np.linalg.inv(np.asarray(ref['w2c'],float)).astype(np.float32);targetpose=np.linalg.inv(np.asarray(view['w2c'],float)).astype(np.float32)
        depthrow=read(OUT/'depth_gpu_v1'/scene/'summary.json');alternative=np.load(OUT/'depth_gpu_v1'/scene/'reference_depth.npy')
        variants=[('base','graphdeco',gs),('base_repeat','graphdeco',gs),('backend_only','gsplat',gs)]
        if depthrow['status']=='PASS':variants.append(('depth_only','graphdeco',alternative))
        outputs={};timings={};transport={}
        for name,backend,depth in variants:
            random.seed(12026);np.random.seed(12026);torch.manual_seed(12026);torch.cuda.manual_seed_all(12026)
            result,seconds=model.sample(target_image=targets[backend],reference_image=reference,reference_depth=depth.copy(),K=k.copy(),
                         reference_pose=refpose.copy(),target_pose=targetpose.copy(),prompt=cfg['geoquery']['prompt'])
            result.save(out/(name+'.png'));outputs[name]=np.asarray(result,dtype=np.int16);timings[name]=float(seconds)
            transport[name]={'target_rgb_sha256':sha(ROOT/case['backend_RGB'][backend]),'reference_rgb_sha256':sha(folder/(ref['prefix']+'.png')),
                             'depth_array_sha256':hashlib.sha256(depth.tobytes()).hexdigest(),'K':k.tolist(),'reference_c2w':refpose.tolist(),
                             'target_c2w':targetpose.tolist(),'seed':12026,'prompt':cfg['geoquery']['prompt']}
        differences={name:{'max_uint8':int(abs(image-outputs['base']).max()),'mean_uint8':float(abs(image-outputs['base']).mean()),
                          'changed_fraction':float((image!=outputs['base']).mean())} for name,image in outputs.items() if name!='base'}
        row={'scene':scene,'status':'PASS_INTERFACE_ONLY','differences_vs_base':differences,'native_sample_seconds':timings,'transport':transport,
             'depth_variant_executed':'depth_only' in outputs,'depth_coordinate_status':depthrow['status'],
             'images_sha256':{name:sha(out/(name+'.png')) for name in outputs},'depth_accuracy_and_quality':'UNVERIFIED',
             'official_example_depth_equivalence':'UNVERIFIED','claims':'fixed-input local sensitivity only; output differences are not implementation failure or quality evidence'}
        save(out/'summary.json',row);rows.append(row)
    save(dest/'summary.json',{'status':'COMPLETED_SINGLE_FACTOR_DIAGNOSTIC','cases':rows,'wall_seconds':time.monotonic()-begin,
         'slurm_job_id':os.environ['SLURM_JOB_ID'],'asset_digest':digest,'no_training':True,'held_out_RGB_accessed':False})
    return {'status':'INFERENCE_FINISHED','seconds':time.monotonic()-begin}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=['prepare','depth','generate'],required=True)
    args=parser.parse_args();print(json.dumps({'prepare':prepare,'depth':extract_depth,'generate':generate}[args.mode](),allow_nan=False))
