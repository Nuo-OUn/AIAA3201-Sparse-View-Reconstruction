"""Uniform publisher SfM geometry; initialization colors from sparse8 photos only.

Dense-publisher geometry is explicitly permitted by the approved medium-scale
plan. This is NOT eight-view-only structure/pose recovery. No held-out RGB is
read here; all model arms share this exact immutable initialization.
"""
from common import *
from geometry_math import align_publisher_world,check_pose_alignment
import numpy as np,cv2,struct,time,sys,importlib.util
sys.path.insert(0,str(ROOT))

def native_loader():
    p=ROOT/'vendor/gsfixer_20261012/project_v1/Reconstruction/scene/colmap_loader.py'
    spec=importlib.util.spec_from_file_location('medium32_colmap',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def point_records(path):
    ids=[];points=[];errors=[]
    with Path(path).open('rb') as f:
        count=struct.unpack('<Q',f.read(8))[0];assert 0<count<10000000
        for _ in range(count):
            v=struct.unpack('<QdddBBBd',f.read(43));n=struct.unpack('<Q',f.read(8))[0]
            f.seek(8*n,1);ids.append(v[0]);points.append(v[1:4]);errors.append(v[-1])
        assert f.read(1)==b''
    return np.asarray(ids,dtype=np.int64),np.asarray(points),np.asarray(errors)

def intrinsic(cam):
    p=cam.params
    if cam.model=='PINHOLE':fx,fy,cx,cy=p;d=np.zeros(5)
    elif cam.model=='SIMPLE_PINHOLE':fx,cx,cy=p;fy=fx;d=np.zeros(5)
    elif cam.model=='SIMPLE_RADIAL':fx,cx,cy,k=p;fy=fx;d=np.array([k,0,0,0,0])
    elif cam.model=='RADIAL':fx,cx,cy,k1,k2=p;fy=fx;d=np.array([k1,k2,0,0,0])
    elif cam.model=='OPENCV':fx,fy,cx,cy,k1,k2,p1,p2=p;d=np.array([k1,k2,p1,p2,0])
    else:raise ValueError('Unsupported publisher camera model '+cam.model)
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]),d

def model_for(q):
    if q['source']=='legacy':candidates=[ROOT/'data/raw/consistency_gs_scale_20261025'/q['scene']/'sparse/0']
    else:
        rev=read(CODE/'geometry_candidates_v3.json')['revision'];d=read(HOME/'data/DL3DV/DL3DV-ALL-ColmapCache'/rev/q['capture']/'complete.json')
        for p in d['files']:assert sha(p['path'])==p['sha256']
        candidates=[Path(p) for p in d['model_directories']]
    loader=native_loader();required={f['uid'] for f in q['frames']};matching=[]
    for p in candidates:
        images=loader.read_extrinsics_binary(p/'images.bin')
        if required<=set(images) and all(Path(images[f['uid']].name).name==Path(f['raw']['path']).name for f in q['frames']):matching.append((p,images))
    assert len(matching)==1,('Unique publisher model/name/ID match required',q['scene'],len(matching))
    p,images=matching[0];return p,images,loader.read_intrinsics_binary(p/'cameras.bin')

def build(scene):
    from p4.geometry import ColmapModel,ColmapCamera,ColmapImage,ColmapPoint,write_colmap_text
    from p4.train import validate_training_dataset
    cv2.setNumThreads(1);start=time.monotonic();qp=RUN/'qualification/scenes'/(scene+'.json');q=read(qp)
    out=RUN/'publisher_sparse'/scene;receipt=out/'complete.json'
    if receipt.exists():
        r=read(receipt);assert r['source_qualification_sha256']==sha(qp)
        for name,d in r['source_files'].items():assert sha(name)==d
        _,fingerprint=validate_training_dataset(out);assert fingerprint==r['dataset_fingerprint'];return r
    ids=q['paths']['sparse_indices'];assert len(ids)==len(set(ids))==8;rows=q['frames'];selected=[rows[i] for i in ids]
    source,images,cameras=model_for(q)
    def pose(row):
        im=images[row['uid']];p=np.eye(4);p[:3,:3]=im.qvec2rotmat();p[:3,3]=im.tvec;return p
    similarity=align_publisher_world([pose(r) for r in selected],[r['w2c'] for r in selected])
    pose_check=check_pose_alignment([pose(r) for r in rows],[r['w2c'] for r in rows],similarity)
    scale,R,t=similarity;point_ids,xyz,error=point_records(source/'points3D.bin');xyz=scale*(xyz@R.T)+t
    finite=np.isfinite(xyz).all(1)&np.isfinite(error);index={int(v):i for i,v in enumerate(point_ids)}
    color_sum=np.zeros((len(xyz),3));color_count=np.zeros(len(xyz),dtype=np.int32);pixel_errors=[];observations=[]
    for row in selected:
        # These are the only RGB files opened by initialization.
        rgb=cv2.imread(row['image_path']);assert rgb is not None and sha(row['image_path'])==row['rgb']['sha256']
        im=images[row['uid']];cam=cameras[im.camera_id];oldK,dist=intrinsic(cam)
        valid=np.array([int(i) in index for i in im.point3D_ids]);pids=im.point3D_ids[valid];xy=im.xys[valid]
        ix=np.array([index[int(i)] for i in pids],dtype=np.int64);K=np.asarray(row['K']);w=np.asarray(row['w2c'])
        expected=cv2.undistortPoints(np.asarray(xy,dtype=np.float64).reshape(-1,1,2),oldK,dist,P=K).reshape(-1,2)
        camera=xyz[ix]@w[:3,:3].T+w[:3,3];uv=camera@K.T
        uv=uv[:,:2]/np.where(np.abs(uv[:,2:])>1e-12,uv[:,2:],1)
        err=np.linalg.norm(uv-expected,axis=1)
        keep=finite[ix]&(camera[:,2]>0)&(err<=2)&(uv[:,0]>=.5)&(uv[:,0]<719.5)&(uv[:,1]>=.5)&(uv[:,1]<479.5)
        chosen=ix[keep];locations=np.floor(uv[keep]).astype(int)
        colors=rgb[locations[:,1],locations[:,0],::-1]
        np.add.at(color_sum,chosen,colors);np.add.at(color_count,chosen,1);pixel_errors.extend(err[keep].tolist())
        observations.append(dict(camera_id=row['camera_id'],publisher_observations=len(ix),accepted_canonical_observations=len(chosen)))
    keep=np.flatnonzero(color_count>0);diagnostics=dict(scene=scene,publisher_points=len(point_ids),sparse8_observed_colored_points=len(keep),
         pose_check=pose_check,observations=observations,median_reprojection_error=float(np.median(pixel_errors)) if pixel_errors else None,
         source_model=str(source),colors='ONLY sparse8 original photographs after canonical crop')
    write(RUN/'publisher_geometry_diagnostics'/(scene+'.json'),diagnostics)
    assert len(keep)>=1000,('Insufficient publisher points observed in sparse8',scene,len(keep))
    model=ColmapModel();(out/'images').mkdir(parents=True,exist_ok=True)
    for i,row in enumerate(selected):
        rid=i+1;model.cameras[rid]=ColmapCamera(rid,720,480,np.asarray(row['K']));model.images[rid]=ColmapImage(rid,rid,row['image_name'],np.asarray(row['w2c']))
        dest=out/'images'/row['image_name']
        if not dest.exists():dest.symlink_to(row['image_path'])
        assert sha(dest)==row['rgb']['sha256']
    for i,k in enumerate(keep):model.points3D[i+1]=ColmapPoint(i+1,xyz[k],np.rint(color_sum[k]/color_count[k]).astype(np.uint8),float(error[k]))
    write_colmap_text(out/'sparse/0',model)
    disclosure='Publisher full-capture SfM geometry/poses shared by all arms; only sparse8 observed points retained, RGB colors and GS supervision from sparse8 real photos; NOT sparse-only geometry recovery'
    write(out/'manifest.json',dict(schema_version=1,split='train',frames=[dict(name=r['image_name'],sha256=r['rgb']['sha256']) for r in selected],
        test_names=[r['image_name'] for i,r in enumerate(rows) if i not in ids],provenance=disclosure,source_manifest_sha256=sha(qp)))
    _,fingerprint=validate_training_dataset(out)
    r=dict(status='PASS',scene=scene,dataset=str(out),dataset_fingerprint=fingerprint,sparse_indices=ids,sparse_camera_ids=[r['camera_id'] for r in selected],
        initialization_points=len(keep),source_qualification_sha256=sha(qp),source_files={str(source/n):sha(source/n) for n in ('images.bin','cameras.bin','points3D.bin')},
        seconds=time.monotonic()-start,source=disclosure,backend='p4',coordinate_transform=dict(scale=scale,rotation=R.tolist(),translation=t.tolist()),**{k:v for k,v in diagnostics.items() if k!='scene'})
    write(receipt,r);return r
if __name__=='__main__':verify();print(json.dumps(build(sys.argv[1])))
