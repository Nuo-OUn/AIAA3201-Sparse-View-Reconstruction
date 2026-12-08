"""CPU-only image/camera admission and canonical real-photo grids."""
from common import *
from camera_math import *
import cv2,hashlib,traceback,time
from PIL import Image,ImageOps,ImageDraw

LEGACY=('bicycle','bonsai','counter','db_drjohnson','flowers','garden','stump','tandt_truck')
INDOOR={'bonsai','counter','db_drjohnson'}

def image_pointer(p):return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))

def raw_new(row):
    base=HOME/'data/DL3DV/DL3DV-ALL-960P'/row['revision']/'scenes'/row['capture']
    ts=list(base.rglob('transforms.json'));assert len(ts)==1
    t=read(ts[0]);assert t['camera_model']=='OPENCV',t['camera_model']
    frames=[]
    for i,f in enumerate(t['frames']):
        p=ts[0].parent/f['file_path']
        if not p.exists():p=ts[0].parent/'images_4'/Path(f['file_path']).name
        assert p.is_file()
        frames.append(dict(raw=str(p),name=Path(f['file_path']).name,physical_camera_id='DL3DV:'+row['capture']+':'+str(f['colmap_im_id']),
            uid=f['colmap_im_id'],acquisition_order=i,w2c=opengl_to_cv(f['transform_matrix']).tolist(),
            original_size=[f.get('w',t['w']),f.get('h',t['h'])],
            K=[[f.get('fl_x',t['fl_x']),0,f.get('cx',t['cx'])],[0,f.get('fl_y',t['fl_y']),f.get('cy',t['cy'])],[0,0,1]],
            distortion=[f.get(k,t.get(k,0)) for k in ('k1','k2','p1','p2','k3')]))
    return frames,dict(publisher_camera_file=image_pointer(ts[0]),camera_convention='OpenGL c2w to OpenCV w2c; applied_transform already included in frame poses, not applied twice',
                       points='Not included in960P archive; triangulate ONLY fixed sparse8 photos with fixed publisher poses')

def raw_legacy(name):
    f=ROOT/'runs/consistency_gs_scale_assets_20261025/camera_inventory'/(name+'.json');inv=read(f);rows=[]
    for i,x in enumerate(inv['frames']):
        w=np.eye(4);w[:3]=np.asarray(x['w2c'])[:3]
        rows.append(dict(raw=str(ROOT/'data/raw/consistency_gs_scale_20261025'/x['path']),name=x['name'],physical_camera_id=x['physical_camera_id'],
           uid=x['colmap_image_id'],acquisition_order=None,w2c=w.tolist(),original_size=x['size'],K=x['K_source_pixels'],distortion=[0]*5))
    return rows,dict(camera_inventory=image_pointer(f),camera_convention='Existing publisher OpenCV w2c',
                    points='Triangulate ONLY fixed sparse8 photos; same construction as new captures')

def canonicalize(row,name,source):
    out=RUN/'canonical'/name;rows=[];min_retained=1.;phashes=[]
    frames,provenance=raw_legacy(name) if source=='legacy' else raw_new(row)
    assert len(frames)>=97
    (out/'images').mkdir(parents=True,exist_ok=True)
    for i,f in enumerate(frames):
        p=Path(f['raw']);rgb=cv2.imread(str(p),cv2.IMREAD_COLOR);assert rgb is not None,str(p)
        h,w=rgb.shape[:2];assert w>=720 and h>=480,(w,h)
        K=np.asarray(f['K'],dtype=np.float64);K[0,:]*=w/f['original_size'][0];K[1,:]*=h/f['original_size'][1]
        distortion=np.asarray(f['distortion'],dtype=np.float64)
        if np.max(np.abs(distortion))>0:
            newK,roi=cv2.getOptimalNewCameraMatrix(K,distortion,(w,h),0,(w,h))
            rgb=cv2.undistort(rgb,K,distortion,None,newK);K=newK
            x,y,rw,rh=roi;assert rw>=720 and rh>=480
            rgb=rgb[y:y+rh,x:x+rw];K[0,2]-=x;K[1,2]-=y;retained=rw*rh/(w*h)
        else:roi=(0,0,w,h);retained=1.
        box=crop_parameters(rgb.shape[1],rgb.shape[0]);l,t,cw,ch=box;K,H=crop_intrinsics(K,box)
        retained*=cw*ch/(rgb.shape[0]*rgb.shape[1]);min_retained=min(min_retained,retained)
        value=cv2.resize(rgb[t:t+ch,l:l+cw],(720,480),interpolation=cv2.INTER_AREA)
        dst=out/'images'/f'{i:05d}.png'
        if not dst.exists():assert cv2.imwrite(str(dst),value,[cv2.IMWRITE_PNG_COMPRESSION,3])
        else:assert np.array_equal(cv2.imread(str(dst)),value),'Canonical image changed'
        assert np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0
        source_rgb=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
        decoded=hashlib.sha256(str(source_rgb.shape).encode()+source_rgb.tobytes()).hexdigest()
        small=cv2.resize(cv2.cvtColor(value,cv2.COLOR_BGR2GRAY),(9,8),interpolation=cv2.INTER_AREA)
        phash=int.from_bytes(np.packbits(small[:,1:]>small[:,:-1]).tobytes(),'big');phashes.append(phash)
        rows.append(dict(uid=f['uid'],colmapid=f['uid'],name=dst.name,image_name=dst.name,image_path=str(dst),rgb=image_pointer(dst),
            physical_camera_id=f['physical_camera_id'],camera_id=f['physical_camera_id'],K=K.tolist(),w2c=f['w2c'],width=720,height=480,
            raw=image_pointer(p),source_decoded_rgb_sha256=decoded,decoded_rgb_sha256=hashlib.sha256(cv2.cvtColor(value,cv2.COLOR_BGR2RGB).tobytes()).hexdigest(),
            acquisition_order=f['acquisition_order'],crop_fraction=1-retained,preprocessing=dict(original_grid=[w,h],distortion=distortion.tolist(),undistortion_roi=list(roi),aspect_crop=list(box),pixel_transform=H.tolist())))
    paths=ordered_paths(rows,8 if row['role'] in ('train','reserve_train','train_legacy') else 1)
    assert min_retained>=.65,'Excessive crop; technical rejection'
    data=dict(status='PASS',scene=name,capture=row.get('capture',name),role=row['role'],domain=row['domain'],source=source,
       frames=rows,paths=paths,provenance=provenance,min_retained_fraction=min_retained,dhashes=phashes,
       geometry_disclosure='Publisher dense-image camera estimation; fixed sparse8 RGB only for point triangulation, color and GS optimization',
       independent_site_review='PENDING visual and cross-role duplicate checks',job=os.environ['SLURM_JOB_ID'])
    write(RUN/'qualification/scenes'/(name+'.json'),data)
    return data

def main():
    verify();assert os.environ.get('SLURM_JOB_ID');cv2.setNumThreads(1)
    started=time.monotonic();candidates=read(RUN/'scene_candidates.json')['candidates'];todo=[]
    for n in LEGACY:todo.append((dict(role='train_legacy',domain='indoor' if n in INDOOR else 'outdoor'),n,'legacy'))
    for row in candidates:todo.append(({**row,'domain':row['domain_candidate']},'dl3dv_'+row['capture'][:16],'DL3DV'))
    done=[];fail=[]
    for row,name,source in todo:
        dest=RUN/'qualification/scenes'/(name+'.json')
        try:
            repaired=RUN/'qualification/path_repair'/(name+'.json')
            if not dest.exists() and repaired.exists() and read(repaired)['status']=='TECHNICAL_REJECT':
                raise ValueError(read(repaired)['error'])
            d=read(dest) if dest.exists() else canonicalize(row,name,source)
            assert d['status']=='PASS';done.append(d)
            print(json.dumps(dict(scene=name,status='PASS',frames=len(d['frames']),paths=len(d['paths']['paths']))),flush=True)
        except Exception as e:
            failure=dict(scene=name,capture=row.get('capture'),role=row['role'],domain=row['domain'],error=repr(e),traceback=traceback.format_exc())
            fail.append(failure);write(RUN/'qualification/rejections'/(name+'.json'),failure)
            print(json.dumps(dict(scene=name,status='TECHNICAL_REJECT',error=repr(e))),flush=True)
    cross=[];seen={}
    for d in done:
        for f in d['frames']:
            k=f['source_decoded_rgb_sha256']
            if k in seen and seen[k][0]!=d['scene']:cross.append([seen[k][0],d['scene'],f['physical_camera_id']])
            seen[k]=(d['scene'],d['role'])
    # Contact sheets are a fixed uniform index sample for admission, never a score selection.
    dest=RUN/'qualification/contact_sheets';dest.mkdir(parents=True,exist_ok=True)
    for page in range((len(done)+5)//6):
        canvas=Image.new('RGB',(1280,6*175),(245,245,245));draw=ImageDraw.Draw(canvas)
        for line,d in enumerate(done[page*6:(page+1)*6]):
            draw.text((4,line*175+2),d['scene']+' | '+d['role']+' | '+d['domain'],fill='black')
            for col,i in enumerate(np.rint(np.linspace(0,len(d['frames'])-1,5)).astype(int)):
                im=Image.open(d['frames'][i]['image_path']);im.thumbnail((250,145));canvas.paste(im,(col*256,line*175+25))
        canvas.save(dest/f'page_{page:02d}.jpg',quality=88)
    compact=[{k:d[k] for k in ('scene','capture','role','domain','source','min_retained_fraction')}|dict(frames=len(d['frames']),paths=len(d['paths']['paths'])) for d in done]
    write(RUN/'qualification/summary.json',dict(status='REVIEW_REQUIRED',passed=compact,rejected=fail,cross_capture_exact_duplicates=cross,
       seconds=time.monotonic()-started,requires='Review contact sheets for scene identity/domain and freeze32/4/8; do not submit training yet'))

if __name__=='__main__':main()
