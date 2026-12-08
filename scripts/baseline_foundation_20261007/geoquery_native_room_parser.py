"""Native room parser against independent COLMAP binary/rotation decoding.

Known author splits are tested before any training. Intrinsic conventions are
measured separately; unknown original resampling semantics are not declared PASS.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
EVIDENCE=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
OUT=EVIDENCE/'installation_v1'


def save(path,data):
    with path.open('x',encoding='utf8') as f:json.dump(data,f,indent=2)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_cameras(path):
    cameras={}
    with path.open('rb') as f:
        count=struct.unpack('<Q',f.read(8))[0]
        for _ in range(count):
            ident,model,w,h=struct.unpack('<iiQQ',f.read(24))
            if model!=1:raise ValueError('This frozen room check expects the known PINHOLE source')
            fx,fy,cx,cy=struct.unpack('<dddd',f.read(32))
            cameras[ident]={'width':w,'height':h,'K':np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])}
        assert not f.read(1)
    return cameras


def independent_images(path):
    rows={}
    with path.open('rb') as f:
        count=struct.unpack('<Q',f.read(8))[0]
        for _ in range(count):
            values=struct.unpack('<idddddddi',f.read(64));chars=[]
            while True:
                c=f.read(1)
                if c==b'\0':break
                if not c:raise ValueError('Truncated image name')
                chars.append(c)
            name=b''.join(chars).decode('utf8')
            q=np.array(values[1:5]);t=np.array(values[5:8]);camera_id=values[8]
            assert abs(np.linalg.norm(q)-1)<1e-10
            w2c=np.eye(4);w2c[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();w2c[:3,3]=t
            rows[name]={'camera_id':camera_id,'w2c':w2c,'c2w':np.linalg.inv(w2c)}
            observations=struct.unpack('<Q',f.read(8))[0];f.seek(24*observations,1)
        assert not f.read(1)
    return rows


def independent_points(path):
    points=[];colors=[]
    with path.open('rb') as f:
        count=struct.unpack('<Q',f.read(8))[0]
        for _ in range(count):
            values=struct.unpack('<QdddBBBd',f.read(43));points.append(values[1:4]);colors.append(values[4:7])
            tracks=struct.unpack('<Q',f.read(8))[0];f.seek(8*tracks,1)
        assert not f.read(1)
    return np.array(points,dtype=np.float32),np.array(colors,dtype=np.uint8)


def main(*, output=None, reuse_scene=False):
    global OUT
    if output is not None:
        OUT = ROOT / output
        if not OUT.resolve().is_relative_to(EVIDENCE.resolve()):
            raise ValueError('Verification output must stay under dedicated evidence')
        OUT.mkdir(parents=True, exist_ok=False)
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation required')
    scene=ROOT/'data/raw/official_validation/geoquery_room'
    sparse=ROOT/'data/raw/official_validation/mipnerf360/room/sparse'
    source_hashes={p.name:sha(p) for p in (sparse/'0').glob('*.bin')}
    save(OUT/'room_parser_criteria.json',{
        'pose_tolerance':'64*dtype_epsilon*max(1,||w2c||inf*||c2w||inf), per frame, chosen before native output',
        'points_colors':'Exact source binary ->float32 /uint8 equality, normalize=False',
        'indices':'Exact author3/6/9train and39test indices and filenames',
        'RGB_isolation':'Exact decoded RGB identity; no score-based scene/frame choice',
        'intrinsic_scope':'Record unmodified native K versus originalK/4, pixel-extent scale, and ReconFusion JSON. Original resize/crop semantics not established; do not silently correct or declare these equivalent.',
        'source_binary_sha256':source_hashes})
    if (scene/'sparse').exists():
        if not reuse_scene or (scene/'sparse').resolve()!=sparse.resolve():
            raise FileExistsError('Preserve scene assembly')
    else:
        if reuse_scene:raise FileNotFoundError('Expected retained scene assembly')
        (scene/'sparse').symlink_to(sparse,target_is_directory=True)
    for name in ('train_test_split_3.json','train_test_split_6.json','train_test_split_9.json','transforms.json'):
        data=(EVIDENCE/'reconfusion_room_splits'/name).read_bytes()
        if reuse_scene:
            if (scene/name).read_bytes()!=data:raise ValueError('Existing scene metadata changed')
        else:
            with (scene/name).open('xb') as f:f.write(data)
    cameras=independent_cameras(sparse/'0/cameras.bin')
    images=independent_images(sparse/'0/images.bin')
    points,colors=independent_points(sparse/'0/points3D.bin')
    records=[]
    for file in sorted((scene/'images_4').iterdir()):
        with Image.open(file) as im:
            rgb=im.convert('RGB');w,h=rgb.size
            records.append({'name':file.name,'width':w,'height':h,'sha256':sha(file),
                            'decoded_rgb_sha256':hashlib.sha256(struct.pack('<II',w,h)+rgb.tobytes()).hexdigest()})
    assert len(records)==311 and [r['name'] for r in records]==sorted(images)
    expected=json.loads((EVIDENCE/'room_split_verification.json').read_text())
    assert [r['name'] for r in records]==expected['full_ordered_names']
    identity={r['name']:r['decoded_rgb_sha256'] for r in records}
    sys.path.insert(0,str(ROOT/'vendor/geoquery/examples_geoquery/gsplat'))
    from datasets.colmap_sparse_depth import Parser
    checks=[];intrinsics=[]
    for count in (3,6,9):
        native=Parser(str(scene),factor=4,normalize=False,n_views=count,dataset_type='mipnerf360')
        split=json.loads((scene/f'train_test_split_{count}.json').read_text())
        assert native.image_names==sorted(images)
        assert list(native.train_indices)==split['train_ids'] and list(native.test_indices)==split['test_ids']
        assert np.array_equal(native.points,points) and np.array_equal(native.points_rgb,colors)
        assert np.all(np.isfinite(native.points)) and np.array_equal(native.transform,np.eye(4))
        errors=[];tolerances=[]
        for i,name in enumerate(native.image_names):
            reference=images[name];expected_c2w=reference['c2w']
            tol=64*np.finfo(native.camtoworlds.dtype).eps*max(1,np.linalg.norm(reference['w2c'],ord=np.inf)*np.linalg.norm(expected_c2w,ord=np.inf))
            error=float(np.max(np.abs(native.camtoworlds[i]-expected_c2w)))
            assert error<=tol,(name,error,tol)
            errors.append(error);tolerances.append(float(tol))
            assert native.camera_ids[i]==reference['camera_id']
        train_names=[native.image_names[i] for i in native.train_indices]
        test_names=[native.image_names[i] for i in native.test_indices]
        assert not {identity[n] for n in train_names}&{identity[n] for n in test_names}
        checks.append({'train_views':count,'train_names':train_names,'test_names':test_names,
                       'camera_frames':len(native.image_names),'full_source_point_count':len(points),
                       'maximum_pose_error':max(errors),'pose_errors':errors,'per_frame_tolerance':tolerances,
                       'native_points_and_colors_equal_source':True,'decoded_train_test_disjoint':True})
        if count==9:
            dims={r['name']:(r['width'],r['height']) for r in records}
            for ident,camera in cameras.items():
                names=[n for n,v in images.items() if v['camera_id']==ident]
                sizes={dims[n] for n in names};assert len(sizes)==1
                w,h=sizes.pop();raw=camera['K'];factor=raw.copy();factor[:2]/=4
                extent=raw.copy();extent[0]*=w/camera['width'];extent[1]*=h/camera['height']
                actual=native.Ks_dict[ident]
                intrinsics.append({'camera_id':ident,'source_dimensions':[camera['width'],camera['height']],
                    'actual_dimensions':[w,h],'native_K':actual.tolist(),'source_K_over4':factor.tolist(),
                    'extent_resized_K':extent.tolist(),'native_minus_over4_max_abs':float(abs(actual-factor).max()),
                    'native_minus_extent_max_abs':float(abs(actual-extent).max()),
                    'exact_original_resampling_equivalence':'UNVERIFIED'})
    assert {p.name:sha(p) for p in (sparse/'0').glob('*.bin')}==source_hashes
    save(OUT/'room_native_parser.json',{'status':'NATIVE_SOURCE_LOADING_AND_POSE_PASS_INTRINSICS_DIFFERENCES_RECORDED',
        'checks':checks,'intrinsics':intrinsics,'images':records,'gpu_seconds':0,
        'source_binary_unchanged':True,'reference_depth_ready':False,'native_training_executed':False,
        'information_usage':{'cameras_and_pointcloud':'All311-frame author SfM source, not sparse-only SfM initialization.',
            'native_parser_size_probe':'Reads first alphabetical imageDSCF4667.JPG(test) to infer dimensions; not a strict no-test-file-access protocol.',
            'official_vs_project':'This is official-example preparation; never insert these results into the project strict input comparison.'}})
    print(json.dumps({'status':'PASS_WITH_RECORDED_INTRINSIC_PROTOCOL_DIFFERENCES','native_splits':[3,6,9],
                      'test_count':39,'images':311,'points':len(points),'intrinsics':intrinsics}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output')
    parser.add_argument('--reuse-scene',action='store_true')
    args=parser.parse_args()
    main(output=args.output,reuse_scene=args.reuse_scene)
