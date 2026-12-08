"""Independent TRAIN-only image geometry, without alignment or reconstruction."""
import argparse
from datetime import datetime,timezone
import hashlib,json,sqlite3,shutil,tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/colmap_pairs'
SCENES=('Re10k-1','DL3DV-2','Waymo-405841')

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False)
def skew(t):
    x,y,z=t
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
def relative(a,b):
    r=b[:3,:3]@a[:3,:3].T
    return r,b[:3,3]-r@a[:3,3]
def fundamental(a,b,k1,k2):
    r,t=relative(a,b)
    if np.linalg.norm(t)<1e-12:raise ValueError('Zero-baseline pair')
    return np.linalg.inv(k2).T@skew(t/np.linalg.norm(t))@r@np.linalg.inv(k1)
def sampson(f,x,y):
    x=np.column_stack([x,np.ones(len(x))]);y=np.column_stack([y,np.ones(len(y))])
    fx=x@f.T;fty=y@f
    denominator=(fx[:,:2]**2).sum(1)+(fty[:,:2]**2).sum(1)
    valid=denominator>np.finfo(float).tiny
    return np.sqrt((y[valid]*fx[valid]).sum(1)**2/denominator[valid])
def stats(a):
    a=np.asarray(a,dtype=float)
    if not len(a):return {'n':0}
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'p90':float(np.quantile(a,.9)),'p95':float(np.quantile(a,.95)),
            'fraction_le_1_pixel':float(np.mean(a<=1.)),'fraction_le_2_pixels':float(np.mean(a<=2.))}
def angle(r):return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
def positive_depth(a,b,k1,k2,x,y):
    import cv2
    r,t=relative(a,b);t=t/np.linalg.norm(t)
    xn=(np.linalg.inv(k1)@np.column_stack([x,np.ones(len(x))]).T)[:2]
    yn=(np.linalg.inv(k2)@np.column_stack([y,np.ones(len(y))]).T)[:2]
    q=cv2.triangulatePoints(np.column_stack([np.eye(3),np.zeros(3)]),np.column_stack([r,t]),xn,yn)
    valid=np.abs(q[3])>1e-12
    xyz=q[:3,valid]/q[3,valid]
    z1=xyz[2];z2=(r@xyz+t[:,None])[2]
    return {'valid':int(valid.sum()),'total':len(x),'both_positive':int(((z1>0)&(z2>0)).sum()),
            'fraction_both_positive':float(((z1>0)&(z2>0)).mean()) if valid.any() else None}
def selftest():
    k=np.array([[220.,0,128.5],[0,219.,128.5],[0,0,1.]])
    a=np.eye(4);b=np.eye(4);b[0,3]=.3
    xyz=np.array([[x,y,z] for x in (-.3,.2) for y in (-.2,.3) for z in (2.,3.)])
    def project(w):
        q=xyz@w[:3,:3].T+w[:3,3];q=q@k.T;return q[:,:2]/q[:,2,None]
    x,y=project(a),project(b)
    d=sampson(fundamental(a,b,k,k),x,y)
    assert np.max(d)<1e-12
    wrong=b.copy();th=.03;wrong[:3,:3]=np.array([[1,0,0],[0,np.cos(th),-np.sin(th)],[0,np.sin(th),np.cos(th)]])
    assert np.median(sampson(fundamental(a,wrong,k,k),x,y))>1.
    assert positive_depth(a,b,k,k,x,y)['fraction_both_positive']==1.
    assert np.max(np.abs(sampson(17*fundamental(a,b,k,k),x,y)-d))<1e-12
    return {'known_projection_epipolar':'PASS','wrong_rotation_detected':'PASS','cheirality':'PASS','F_scale_invariance':'PASS'}

def scene(name):
    import pycolmap
    base=ROOT/'runs/part1'/name/'colmap';work=base/'colmap_work'
    prep=ROOT/'data/prepared'/name
    manifest=read(prep/'manifest.json');ref=read(prep/'eval_reference.json')
    receipt=read(prep/'reference_verification.json') if not ref.get('pose_convention_verified') else None
    assert manifest['eval_reference_sha256']==sha(prep/'eval_reference.json')
    if receipt:assert receipt['verified'] and receipt['train_rgb_only'] and receipt['reference_sha256']==manifest['eval_reference_sha256']
    train={r['image_name']:r for r in manifest['frames'] if r['split']=='train'}
    references={r['image_name']:r for r in ref['frames'] if r['image_name'] in train}
    model=pycolmap.Reconstruction(work/'selected_text')
    imap={im.name:im for im in model.images.values()}
    assert set(imap)<=set(train)
    poses={};ks={}
    for key in imap:
        row=references[key]
        c=np.asarray(row.get('c2w',row.get('candidate_c2w_unverified')),float)
        if 'c2w' not in row and receipt['selected_convention']=='w2c':c=np.linalg.inv(c)
        poses[key]=np.linalg.inv(c);ks[key]=np.asarray(row['K_processed'],float)
        assert not any(abs(float(x))>1e-12 for x in row['distortion_processed'])
    files=[p for p in (work/'database.db',work/'database.db-wal') if p.exists()]
    before={p.name:sha(p) for p in files}
    with tempfile.TemporaryDirectory(prefix='db_readonly_',dir=OUT) as folder:
        folder=Path(folder)
        for p in files:shutil.copy2(p,folder/p.name)
        connection=sqlite3.connect((folder/'database.db').as_uri()+'?mode=ro',uri=True)
        connection.execute('PRAGMA query_only=ON')
        ids={r[0]:r[1] for r in connection.execute('SELECT image_id,name FROM images')}
        assert set(ids.values())<=set(train)
        rank={key:i for i,key in enumerate(sorted(train))}
        groups=[[] for _ in range(4)]
        for pid,count in connection.execute('SELECT pair_id,rows FROM two_view_geometries WHERE rows>=32 ORDER BY pair_id'):
            j=pid%2147483647;i=(pid-j)//2147483647
            if ids[i] not in imap or ids[j] not in imap:continue
            gap=abs(rank[ids[i]]-rank[ids[j]])
            g=0 if gap<=5 else 1 if gap<=20 else 2 if gap<=80 else 3
            groups[g].append((pid,i,j,count,gap))
        selected=[]
        for g,rows in enumerate(groups):
            indexes=np.unique(np.linspace(0,len(rows)-1,min(32,len(rows)),dtype=int)) if rows else []
            selected.extend((g,*rows[i]) for i in indexes)
        save(OUT/(name+'_selected_pairs.json'),{'selection_before_measurement':True,'rows':selected,'bin_population':[len(x) for x in groups]})
        keypoints={};outputs=[];pixel_all={'native':[],'reference_corner':[],'reference_colmap':[]}
        for group,pid,i,j,count,gap in selected:
            n1,n2=ids[i],ids[j]
            for iid in (i,j):
                if iid not in keypoints:
                    nr,nc,data=connection.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?',(iid,)).fetchone()
                    keypoints[iid]=np.frombuffer(data,dtype=np.float32).reshape(nr,nc)[:,:2].astype(float)
            nr,nc,data=connection.execute('SELECT rows,cols,data FROM two_view_geometries WHERE pair_id=?',(pid,)).fetchone()
            idx=np.frombuffer(data,dtype=np.uint32).reshape(nr,nc)
            x,y=keypoints[i][idx[:,0]],keypoints[j][idx[:,1]]
            aa=np.eye(4);bb=np.eye(4);aa[:3]=imap[n1].cam_from_world().matrix();bb[:3]=imap[n2].cam_from_world().matrix()
            ka=model.cameras[imap[n1].camera_id].calibration_matrix();kb=model.cameras[imap[n2].camera_id].calibration_matrix()
            row={'names':[n1,n2],'pair_id':pid,'rank_gap':gap,'gap_bin':group,'matches':len(x),'variants':{}}
            for variant,a,b,k1,k2 in [('native',aa,bb,ka,kb),('reference_corner',poses[n1],poses[n2],ks[n1],ks[n2]),('reference_colmap',poses[n1],poses[n2],ks[n1].copy(),ks[n2].copy())]:
                if variant=='reference_colmap':k1[:2,2]+=.5;k2[:2,2]+=.5
                try:
                    d=sampson(fundamental(a,b,k1,k2),x,y)
                    row['variants'][variant]={'sampson_pixels':stats(d),'cheirality':positive_depth(a,b,k1,k2,x,y)}
                    pixel_all[variant].extend(d.tolist())
                except ValueError as exc:row['variants'][variant]={'skip':str(exc)}
            rn,tn=relative(aa,bb);rr,tr=relative(poses[n1],poses[n2])
            row['relative_rotation_difference_deg']=angle(rn@rr.T)
            row['relative_translation_difference_deg']=float(np.degrees(np.arccos(np.clip(np.dot(tn,tr)/(np.linalg.norm(tn)*np.linalg.norm(tr)),-1,1))))
            outputs.append(row)
        connection.close()
    assert before=={p.name:sha(p) for p in files}
    aggregate={v:stats(a) for v,a in pixel_all.items()}
    save(OUT/(name+'.json'),{'status':'MEASURED_NOT_GT_CERTIFICATION','scene':name,'pairs':outputs,'aggregate_sampson_pixels':aggregate,
        'relative_rotation_difference_deg':stats([r['relative_rotation_difference_deg'] for r in outputs]),
        'reference_sha256':sha(prep/'eval_reference.json'),'database_sha256':before,'database_unchanged':True,
        'reference_used_only_by_evaluator':True,'native_same_matches_fit_bias_disclosed':True})
    return {'scene':name,'pair_count':len(outputs),'aggregate_sampson_pixels':aggregate,
            'relative_rotation_deg_median':float(np.median([r['relative_rotation_difference_deg'] for r in outputs]))}

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['prepare','run'],required=True);a=p.parse_args()
    if a.mode=='prepare':
        save(OUT/'criteria.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(__file__),
            'selftest':selftest(),'scenes':SCENES,'input':'TRAIN-only existing COLMAP verified SIFT matches; no model/reference conversion shared with project',
            'sampling':'Pairs with>=32matches; rank-gap bins<=5,<=20,<=80,>80; evenly spaced32pairs/bin in pairID order',
            'interpretation':'Descriptive consistency, no arbitrary model-quality PASS threshold. Native poses were fitted to these matches; reference is an estimated trajectory, not certified sensorGT.',
            'intrinsics':'Report both declared+0.5 COLMAP convention and original corner convention; never select alignment/offset using test render scores',
            'no_gpu':True,'no_training':True,'no_new_source_download':True})
        print('PREPARED_WITH_SYNTHETIC_CONTROLS');return
    assert read(OUT/'criteria.json')['source_sha256']==sha(__file__)
    results=[scene(n) for n in SCENES]
    save(OUT/'summary.json',{'status':'MEASURED','results':results,'criteria_sha256':sha(OUT/'criteria.json'),'gpu_seconds':0})
    print(json.dumps(results))

if __name__=='__main__':main()
