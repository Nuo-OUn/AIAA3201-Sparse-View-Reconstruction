"""CPU-only raw image / camera qualification. Does not create or train a GS model."""
import collections, hashlib, json, math, struct
from pathlib import Path
import numpy as np
from PIL import Image
from .acquire import RUN, RAW, save, digest

def unpack(f,fmt):
    n=struct.calcsize('<'+fmt);b=f.read(n)
    if len(b)!=n:raise ValueError('Truncated COLMAP binary')
    return struct.unpack('<'+fmt,b)

def rotation(q):
    q=np.array(q,dtype=np.float64)
    if not np.isfinite(q).all() or abs(np.linalg.norm(q)-1)>1e-6:raise ValueError('Invalid quaternion')
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def binary_model(folder):
    cams={};images=[]
    with (folder/'cameras.bin').open('rb') as f:
        for _ in range(unpack(f,'Q')[0]):
            cid,model,w,h=unpack(f,'iiQQ')
            if model not in (0,1):raise ValueError(f'Unsupported non-pinhole camera {model}; no automatic conversion')
            par=unpack(f,'d'*(3 if model==0 else 4))
            fx,fy,cx,cy=(par[0],par[0],*par[1:]) if model==0 else par
            cams[cid]=dict(width=w,height=h,fx=fx,fy=fy,cx=cx,cy=cy,model=model)
        if f.read(1):raise ValueError('Camera suffix')
    with (folder/'images.bin').open('rb') as f:
        for _ in range(unpack(f,'Q')[0]):
            a=unpack(f,'idddddddi');name=bytearray()
            while True:
                b=f.read(1)
                if b==b'\0':break
                if not b:raise ValueError('Truncated image name')
                name.extend(b)
            count=unpack(f,'Q')[0];f.seek(count*24,1)
            images.append(dict(id=a[0],q=a[1:5],t=a[5:8],camera_id=a[8],name=name.decode('utf8')))
        if f.read(1):raise ValueError('Image suffix')
    return cams,images

def text_model(folder):
    cams={};images=[]
    for line in (folder/'cameras.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):continue
        v=line.split();cid=int(v[0]);model=v[1];w,h=map(int,v[2:4]);p=list(map(float,v[4:]))
        if model=='PINHOLE':fx,fy,cx,cy=p
        elif model=='SIMPLE_PINHOLE':fx,cx,cy=p;fy=fx
        else:raise ValueError('Unsupported ETH camera '+model)
        cams[cid]=dict(width=w,height=h,fx=fx,fy=fy,cx=cx,cy=cy,model=model)
    lines=iter((folder/'images.txt').read_text().splitlines())
    for line in lines:
        if not line.strip() or line.startswith('#'):continue
        v=line.split();images.append(dict(id=int(v[0]),q=list(map(float,v[1:5])),t=list(map(float,v[5:8])),camera_id=int(v[8]),name=v[9]))
        next(lines)  # May be empty: the COLMAP observations row.
    return cams,images

def audit_scene(s):
    base=RAW/s['scene']
    if s['scene']=='eth3d_facade':
        matches=list(base.rglob('dslr_calibration_undistorted/cameras.txt'))
        if len(matches)!=1:raise ValueError('ETH3D calibration not uniquely found')
        cams,images=text_model(matches[0].parent)
        roots=[matches[0].parent.parent/'images',matches[0].parent.parent]
        def locate(name):
            found=[p/name for p in roots if (p/name).is_file()]
            if len(found)!=1:raise ValueError('ETH3D filename mapping ambiguous '+name)
            return found[0]
    else:
        cams,images=binary_model(base/'sparse/0')
        def locate(name):return base/s['image_directory']/name
    assert len(set(x['id'] for x in images))==len(images)
    assert len(set(x['name'] for x in images))==len(images)
    rows=[];centers=[];rot=[]
    for x in sorted(images,key=lambda x:x['name']):
        p=locate(x['name']);c=cams[x['camera_id']];R=rotation(x['q']);t=np.array(x['t'])
        if not np.isfinite(t).all() or abs(np.linalg.det(R)-1)>1e-7:raise ValueError('Invalid pose')
        with Image.open(p) as im:
            rgb=np.asarray(im.convert('RGB'));w,h=im.size
        if w<720 or h<480:raise ValueError(f'Image below training resolution: {p} {w}x{h}')
        sx,sy=w/c['width'],h/c['height']
        # Preserve original camera coordinates; this is a documented rescale, not a new crop/pose fit.
        K=[[c['fx']*sx,0,c['cx']*sx],[0,c['fy']*sy,c['cy']*sy],[0,0,1]]
        if not all(math.isfinite(v) and v>0 for v in [K[0][0],K[1][1]]):raise ValueError('Invalid focal length')
        center=-R.T@t;centers.append(center);rot.append(R)
        pixel_sha=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
        rows.append(dict(physical_camera_id=f"{s['source']}:{s['scene']}:{x['id']}:{x['name']}",
                         colmap_image_id=x['id'],intrinsics_id=x['camera_id'],name=x['name'],
                         path=p.relative_to(RAW).as_posix(),size=[w,h],sha256=digest(p),decoded_rgb_sha256=pixel_sha,
                         K_source_pixels=K,w2c=[[*R[i],t[i]] for i in range(3)],camera_center=center.tolist()))
    centers=np.array(centers);scale=float(np.linalg.norm(centers-centers.mean(0),axis=1).mean())
    if scale<=0:raise ValueError('Degenerate camera centers')
    jumps=np.linalg.norm(np.diff(centers,axis=0),axis=1)/scale
    angles=np.array([math.degrees(math.acos(np.clip((np.trace(b@a.T)-1)/2,-1,1))) for a,b in zip(rot[:-1],rot[1:])])
    assert len(rows)>=49
    # Four deterministic candidate windows, with 65 actual observations when available.
    length=min(65,len(rows));starts=sorted(set(np.linspace(0,len(rows)-length,4).round().astype(int).tolist()))
    windows=[]
    for start in starts:
        normal=np.linspace(0,length-1,49).round().astype(int).tolist()
        rng=np.random.default_rng(20261025+start)
        internal=sorted(rng.choice(np.arange(1,length-1),47,replace=False).tolist())
        nonuniform=[0,*internal,length-1]
        shared=sorted((set(normal)&set(nonuniform))-{0,length-1})
        assert len(shared)>=3 and normal!=nonuniform
        windows.append(dict(start=start,source_count=length,normal_indices=[start+i for i in normal],
                            nonuniform_indices=[start+i for i in nonuniform],common_internal_count=len(shared),
                            max_adjacent_rotation_degrees=float(angles[start:start+length-1].max()),
                            max_adjacent_center_jump_normalized=float(jumps[start:start+length-1].max())))
    if s['role']=='train' and len(windows)!=4:raise ValueError('Cannot build four distinct windows')
    save(RUN/'camera_inventory'/(s['scene']+'.json'),dict(scene=s['scene'],role=s['role'],frames=rows,
        candidate_windows=windows,camera_order='original filenames, no similarity-based reordering',
        intrinsics_scaling='actual downloaded size divided by original COLMAP dimensions',
        geometric_reference='publisher estimated/calibrated cameras, no new estimation',
        sequence_review_required=True))
    return dict(scene=s['scene'],role=s['role'],frames=len(rows),camera_models=sorted(set(str(c['model']) for c in cams.values())),
                min_size=[min(r['size'][0] for r in rows),min(r['size'][1] for r in rows)],
                pixel_hashes=[r['decoded_rgb_sha256'] for r in rows],camera_mapping='EXACT_FILENAME_PASS',
                poses_finite_and_proper_rotation=True,candidate_windows=len(windows),
                adjacent_rotation_median_p95_max=np.quantile(angles,[.5,.95,1]).tolist(),
                adjacent_center_step_median_p95_max=np.quantile(jumps,[.5,.95,1]).tolist(),
                raw_asset_check='PASS',final_training_ready=False,
                missing=['new scene sparse 7k defect model','render/camera correspondence gate','frozen final pair/reference schedule'])

def main():
    plan=json.loads((RUN/'planning/acquisition.json').read_text());results=[];errors=[]
    for scene in plan['scenes']:
        try:
            d=audit_scene(scene);results.append(d);print(scene['scene'],d['frames'],d['min_size'],flush=True)
        except Exception as e:errors.append(dict(scene=scene['scene'],error=repr(e)));print(scene['scene'],repr(e),flush=True)
    train=set(x for r in results if r['role']=='train' for x in r['pixel_hashes'])
    held=set(x for r in results if r['role']=='locked_evaluation' for x in r['pixel_hashes'])
    overlap=sorted(train&held)
    if overlap:errors.append(dict(error='EXACT_DECODED_RGB_CROSS_ROLE_OVERLAP',count=len(overlap)))
    for r in results:del r['pixel_hashes']
    save(RUN/'data_audit.json',dict(status='RAW_ASSETS_PASS' if not errors else 'PARTIAL_QUALIFICATION',
          scenes=results,errors=errors,total_registered_images=sum(x['frames'] for x in results),
          exact_cross_role_rgb_overlap=len(overlap),scene_identity_not_same_as_sensor_camera_id=True,
          caveats=['Camera calibration does not prove smooth video chronology; inspect pose jumps before freezing pairs.',
                   'No quality metrics or validation model scores used for scene selection.',
                   'Asset readiness does not mean new sparse 7k models or conditioning caches exist.'],GPU_jobs_submitted=0))

if __name__=='__main__':main()
