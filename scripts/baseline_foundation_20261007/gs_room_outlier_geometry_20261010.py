"""Read-only CPU diagnosis of room/DSCF4771; no training or model filtering.

Geometry rankings select diagnostic candidates without looking at reference RGB.
These are not rejection rules for a benchmark or a proposed model repair.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
PRIOR = BASE / 'followthrough_20261009/gs_room_debug_v1'
OUT = BASE / 'followthrough_20261009/room_outlier_diagnosis_20261010'
VENDOR = ROOT / 'vendor/gaussian-splatting'
DATA = BASE / 'official_gs_room/dataset/mipnerf360/room'
FRAME = 'DSCF4771.JPG'
PARAMS = ('xyz', 'features_dc', 'features_rest', 'scaling', 'rotation', 'opacity')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def source_record(path):
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def quaternion_matrices(raw):
    q = np.asarray(raw, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1).reshape(-1,3,3)


def screen_geometry(xyz, logs, rotations, camera):
    """Float64 Jacobian diagnostic, including native 1.3FoV clamp and 0.3 blur.

    This approximates CUDA screening, not an independent renderer equivalence
    proof. Native CUDA radii will be checked separately before causal ablation.
    """
    w2c = np.asarray(camera['w2c'])
    view = np.asarray(xyz, dtype=np.float64) @ w2c[:3,:3].T + w2c[:3,3]
    depth = view[:,2]
    safe = np.where(abs(depth) > 1e-15, depth, 1e-15)
    fx, fy, width, height = (camera[k] for k in ('fx','fy','width','height'))
    ratio = view[:,:2] / safe[:,None]
    xy = ratio * [fx, fy] + [(width-1)/2, (height-1)/2]
    clipped = np.clip(ratio, [-1.3*width/(2*fx), -1.3*height/(2*fy)],
                            [1.3*width/(2*fx), 1.3*height/(2*fy)])
    jac = np.zeros((len(xyz),2,3))
    jac[:,0,0] = fx/safe; jac[:,1,1] = fy/safe
    jac[:,0,2] = -fx*clipped[:,0]/safe
    jac[:,1,2] = -fy*clipped[:,1]/safe
    # World covariance is R diag(exp(log_scale)^2) R^T, q order wxyz.
    rotation = quaternion_matrices(rotations)
    axes = rotation * np.exp(np.asarray(logs,dtype=np.float64))[:,None,:]
    projected = jac @ (w2c[:3,:3] @ axes)
    cov = projected @ projected.transpose(0,2,1)
    cov[:,0,0] += .3; cov[:,1,1] += .3
    eigen = np.linalg.eigvalsh(cov)
    # Native uses max(0.1, mid^2-det), not the exact eigen discriminant.
    mid = .5*(cov[:,0,0]+cov[:,1,1]); det = np.linalg.det(cov)
    radius = np.ceil(3*np.sqrt(mid+np.sqrt(np.maximum(.1,mid*mid-det))))
    return depth, xy, cov, radius, eigen


def load_camera():
    path = VENDOR / 'scene/colmap_loader.py'
    spec = importlib.util.spec_from_file_location('outlier_colmap_loader', path)
    loader = importlib.util.module_from_spec(spec); spec.loader.exec_module(loader)
    images = loader.read_extrinsics_binary(DATA / 'sparse/0/images.bin')
    cameras = loader.read_intrinsics_binary(DATA / 'sparse/0/cameras.bin')
    image, = [r for r in images.values() if r.name == FRAME]
    intr = cameras[image.camera_id]
    assert intr.model == 'PINHOLE'
    from PIL import Image
    with Image.open(DATA / 'images_2' / FRAME) as im:
        width, height = im.size
    pose = np.eye(4); pose[:3,:3] = image.qvec2rotmat(); pose[:3,3] = image.tvec
    return {'name': FRAME, 'image_id': int(image.id), 'camera_id': int(image.camera_id),
            'qvec_wxyz': image.qvec.tolist(), 'tvec_w2c': image.tvec.tolist(),
            'w2c': pose.tolist(), 'width': width, 'height': height,
            'fx': intr.params[0] * width/intr.width, 'fy': intr.params[1] * height/intr.height,
            'source_dimensions': [intr.width,intr.height], 'source_intrinsics': intr.params.tolist(),
            'convention': 'Official centered FoV; integer CUDA raster pixels cx=(W-1)/2, cy=(H-1)/2.',
            'sources': [source_record(DATA/'sparse/0'/f) for f in ('images.bin','cameras.bin')]}


def ply_arrays(path):
    from plyfile import PlyData
    data = PlyData.read(path)['vertex'].data
    def fields(names):
        return np.stack([data[n] for n in names],axis=1)
    arrays = [fields(['x','y','z']), fields(['f_dc_'+str(i) for i in range(3)])[:,None,:],
              fields(['f_rest_'+str(i) for i in range(45)]).reshape(-1,3,15).transpose(0,2,1),
              fields(['scale_'+str(i) for i in range(3)]), fields(['rot_'+str(i) for i in range(4)]),
              fields(['opacity'])]
    return dict(zip(PARAMS,arrays))


def rank_model(arrays, camera):
    count = len(arrays['xyz']); rows = []
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('Nonfinite model parameters')
    if np.any(np.linalg.norm(arrays['rotation'],axis=1) == 0):
        raise ValueError('Zero quaternion')
    radius_all = []; depths_all = []; largest = []; near = []
    for start in range(0,count,50000):
        stop = min(start+50000,count)
        depth, xy, cov, radius, eigen = screen_geometry(arrays['xyz'][start:stop], arrays['scaling'][start:stop],
                                                       arrays['rotation'][start:stop],camera)
        op = 1/(1+np.exp(-arrays['opacity'][start:stop,0].astype(np.float64)))
        visible = (depth>.2) & (op>=1/255) & (xy[:,0]+radius>=0) & (xy[:,0]-radius<camera['width']) \
                  & (xy[:,1]+radius>=0) & (xy[:,1]-radius<camera['height'])
        broad = visible & (radius>=80)
        # Upper footprint score, geometric only. No reference RGB, error, or PSNR.
        score = op*np.sqrt(np.maximum(np.linalg.det(cov),0))
        ids = np.flatnonzero(broad)
        top = ids[np.argsort(score[ids])[-20:]]
        front = ids[np.argsort(depth[ids])[:20]]
        for selected, target in ((top,largest),(front,near)):
            for j in selected:
                target.append({'id': int(start+j), 'camera_depth': float(depth[j]), 'pixel_center': xy[j].tolist(),
                               'radius_float64': float(radius[j]), 'opacity': float(op[j]), 'score': float(score[j]),
                               'eigen_2D': eigen[j].tolist(), 'scale_world': np.exp(arrays['scaling'][start+j].astype(float)).tolist(),
                               'xyz': arrays['xyz'][start+j].tolist(), 'cov_2D': cov[j].tolist()})
        radius_all.append(radius[visible]); depths_all.append(depth[visible])
    largest = sorted(largest,key=lambda r:(-r['score'],r['id']))[:20]
    near = sorted(near,key=lambda r:(r['camera_depth'],r['id']))[:20]
    ids = sorted({r['id'] for r in largest+near})
    return {'count': count, 'all_parameters_finite': True, 'candidate_ids': ids,
            'selection': 'union(top20 opacity*sqrt(det_cov2D), nearest20 depth); z>0.2, opacity>=1/255, radius>=80, intersects frame; no GT use',
            'top_footprint': largest, 'nearest_broad': near,
            'visible_radius_quantiles_50_90_99_999_max': np.quantile(np.concatenate(radius_all),[.5,.9,.99,.999,1]).tolist(),
            'visible_depth_quantiles_0_1_50_99_100': np.quantile(np.concatenate(depths_all),[0,.01,.5,.99,1]).tolist()}


def cpu():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run on an allocated CPU node')
    if os.environ.get('SLURM_JOB_GPUS') or os.environ.get('SLURM_STEP_GPUS'):
        raise RuntimeError('CPU diagnosis must not reserve GPU')
    start = time.monotonic()
    if (OUT/'cpu/completed.json').exists():
        raise FileExistsError('Immutable result exists')
    import torch
    torch.set_num_threads(2)
    commit = subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()
    if commit != '54c035f7834b564019656c3e3fcc3646292f727d':
        raise ValueError('Official version drift')
    criteria = {'scope':'Read-only outlier geometry and serialization; not benchmark equivalence or model repair',
                'parameter_export_tolerance':0, 'parameters':list(PARAMS), 'SH_degree_required':3,
                'ranking':'Geometry only; at most40 candidates per saved model',
                'radius_threshold_px':80, 'native_z_cull':.2, 'opacity_min':1/255,
                'numeric_equivalence_inferred_from_rank':False, 'script':source_record(Path(__file__).resolve())}
    save(OUT/'cpu/criteria.json', criteria)
    camera = load_camera(); save(OUT/'camera.json',camera)
    final_receipt = read(PRIOR/'segments/0002/receipt.json')
    first_receipt = read(PRIOR/'segments/0001/receipt.json')
    checkpoints = [Path(final_receipt['archive_checkpoint_path']), Path(first_receipt['archive_checkpoint_path'])]
    for path, receipt in zip(checkpoints,(final_receipt,first_receipt)):
        if sha(path) != receipt['archive_checkpoint_sha256']:
            raise ValueError('Frozen checkpoint hash mismatch')
    project_ply = PRIOR/'training/point_cloud/iteration_30000/point_cloud.ply'
    official_ply = BASE/'official_gs_room/full/model/point_cloud/iteration_30000/point_cloud.ply'
    models = {}; sources = [source_record(p) for p in [*checkpoints,project_ply,official_ply]]
    arrays = ply_arrays(project_ply)
    payload = torch.load(checkpoints[0],map_location='cpu',weights_only=False)
    assert payload['iteration']==30000 and payload['gaussians'][0]==3
    comparisons = {}
    for idx, name in enumerate(PARAMS,1):
        captured = payload['gaussians'][idx].detach().numpy()
        value = arrays[name]
        comparisons[name] = {'shape':list(value.shape), 'shape_equal':list(value.shape)==list(captured.shape),
                             'exact_equal':bool(np.array_equal(value,captured)),
                             'max_abs_difference':float(np.max(np.abs(value-captured)))}
    if not all(v['exact_equal'] for v in comparisons.values()):
        save(OUT/'cpu/export_comparison.json',comparisons)
        raise ValueError('PLY/checkpoint differ')
    del payload; gc.collect()
    models['project_30000'] = rank_model(arrays,camera); del arrays; gc.collect()
    payload = torch.load(checkpoints[1],map_location='cpu',weights_only=False)
    assert payload['iteration']==17165
    arrays = {name:payload['gaussians'][idx].detach().numpy() for idx,name in enumerate(PARAMS,1)}
    models['project_17165'] = rank_model(arrays,camera); del arrays,payload; gc.collect()
    arrays = ply_arrays(official_ply)
    models['official_30000'] = rank_model(arrays,camera); del arrays; gc.collect()
    result = {'status':'PASS_EXACT_CHECKPOINT_PLY_EXPORT_WITH_DESCRIPTIVE_GEOMETRY', 'job_id':os.environ['SLURM_JOB_ID'],
              'official_commit':commit, 'sources':sources, 'export_comparison':comparisons, 'models':models,
              'camera_sha256':sha(OUT/'camera.json'), 'wall_seconds':time.monotonic()-start,
              'limitation':'Rankings are possible occluders, not proven causes. No point removed, original result untouched.'}
    save(OUT/'cpu/completed.json',result)
    print(json.dumps({'status':result['status'],'wall_seconds':result['wall_seconds'],
                      'candidate_counts':{k:len(v['candidate_ids']) for k,v in models.items()}}))


class GeometryTests(unittest.TestCase):
    def test_rotation_axes(self):
        q=np.array([[1.,0,0,0],[np.sqrt(.5),0,0,np.sqrt(.5)]])
        r=quaternion_matrices(q)
        np.testing.assert_allclose(r[0],np.eye(3),atol=1e-15)
        np.testing.assert_allclose(r[1]@np.array([1.,0,0]),[0,1,0],atol=1e-15)

    def test_known_projection_covariance(self):
        camera={'w2c':np.eye(4).tolist(),'fx':200.,'fy':300.,'width':100,'height':80}
        depth,xy,cov,radius,eigen=screen_geometry(np.array([[0.,0,2.]]),np.log([[.1,.2,.3]]),np.array([[1.,0,0,0]]),camera)
        np.testing.assert_allclose(depth,[2.]);np.testing.assert_allclose(xy,[[49.5,39.5]])
        np.testing.assert_allclose(cov,[[[100.3,0],[0,900.3]]],rtol=1e-14)
        self.assertEqual(radius[0],91)

    def test_depth_and_translation(self):
        camera={'w2c':np.eye(4).tolist(),'fx':200.,'fy':300.,'width':100,'height':80}
        camera['w2c'][0][3]=1.;camera['w2c'][2][3]=2.
        d,xy,*_=screen_geometry(np.array([[-1.,0,2.]]),np.log([[.1,.2,.3]]),np.array([[2.,0,0,0]]),camera)
        np.testing.assert_allclose(d,[4.]);np.testing.assert_allclose(xy,[[49.5,39.5]])

    def test_rotation_changes_anisotropic_axes(self):
        camera={'w2c':np.eye(4).tolist(),'fx':200.,'fy':200.,'width':100,'height':80}
        _,_,cov,*_=screen_geometry(np.array([[0.,0,2.]]),np.log([[.1,.2,.3]]),np.array([[np.sqrt(.5),0,0,np.sqrt(.5)]]),camera)
        np.testing.assert_allclose(cov,[[[400.3,0],[0,100.3]]],atol=1e-12)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['cpu','selftest']);args=parser.parse_args()
    if args.mode=='selftest':
        unittest.main(argv=[sys.argv[0]])
    else:
        cpu()
