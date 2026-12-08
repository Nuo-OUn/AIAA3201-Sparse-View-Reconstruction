"""Pure geometry contracts, independently checked before GPU work."""
import numpy as np

def opengl_to_cv(c2w):
    c2w=np.asarray(c2w,dtype=np.float64)
    assert c2w.shape==(4,4) and np.isfinite(c2w).all()
    assert np.allclose(c2w[3],[0,0,0,1],atol=1e-8)
    assert np.allclose(c2w[:3,:3].T@c2w[:3,:3],np.eye(3),atol=1e-5)
    assert abs(np.linalg.det(c2w[:3,:3])-1)<1e-5
    return np.linalg.inv(c2w@np.diag([1.,-1.,-1.,1.]))

def crop_parameters(width,height):
    assert width>=720 and height>=480,'No detail upsampling allowed'
    if width/height>1.5:ch=height;cw=int(height*1.5)
    else:cw=width;ch=int(width/1.5)
    left=(width-cw)//2;top=(height-ch)//2
    assert cw>=720 and ch>=480
    return left,top,cw,ch

def crop_intrinsics(K,box):
    l,t,w,h=box;sx,sy=720/w,480/h
    # OpenCV resampling maps output centers back with (p+.5)/s-.5.
    H=np.array([[sx,0,sx*(.5-l)-.5],[0,sy,sy*(.5-t)-.5],[0,0,1.]])
    return H@np.asarray(K),H

def camera_distances(rows):
    poses=np.asarray([r['w2c'] for r in rows]);c=np.linalg.inv(poses)[:,:3,3]
    scale=np.linalg.norm(c-c.mean(0),axis=1).mean();assert scale>1e-8
    distance=np.linalg.norm(c[:,None]-c[None,:],axis=-1)/scale
    r=poses[:,:3,:3];angle=np.arccos(np.clip((np.einsum('aij,bij->ab',r,r)-1)/2,-1,1))
    return distance,angle

def ordered_paths(rows,paths=8):
    """Geometry-only order; fixed8 real endpoints, never scores/GT interpolation."""
    n=len(rows);assert n>=97
    distance,angle=camera_distances(rows);cost=distance+angle/np.pi
    # DL3DV real video has acquisition order; legacy captures have camera proximity order.
    if all(r.get('acquisition_order') is not None for r in rows):
        order=sorted(range(n),key=lambda i:rows[i]['acquisition_order'])
        orders=[order]
    else:
        orders=[]
        for start in np.rint(np.linspace(0,n-1,min(16,n))).astype(int):
            remaining=set(range(n))-{int(start)};order=[int(start)]
            while remaining:
                j=min(remaining,key=lambda k:(cost[order[-1],k],k));order.append(j);remaining.remove(j)
            orders.append(order)
    # A greedy path can append a distant leftover cluster at its end. Retain a
    # continuous geometric segment rather than create an artificial camera cut.
    segments=[]
    for order in orders:
        cuts=[0]+[i+1 for i,(x,y) in enumerate(zip(order,order[1:])) if angle[x,y]>np.deg2rad(45) or distance[x,y]>.6]+[n]
        segments.extend(order[a:b] for a,b in zip(cuts,cuts[1:]))
    order=min(segments,key=lambda p:(-len(p),p))
    assert len(order)>=.8*n,'No continuous path covering80% of registered cameras'
    m=len(order)
    refs=sorted(set(int(x) for x in np.rint(np.linspace(0,m-1,8))))
    assert len(refs)==8
    candidates=[]
    for a in range(8):
        for b in range(a+1,8):
            # Other sparse references are excluded from interior supervised targets.
            ids=[order[refs[a]]]+[order[k] for k in range(refs[a]+1,refs[b]) if k not in refs]+[order[refs[b]]]
            if len(ids)<60:continue
            ar=np.array([angle[x,y] for x,y in zip(ids,ids[1:])]);dr=np.array([distance[x,y] for x,y in zip(ids,ids[1:])])
            if np.rad2deg(ar).max()>45 or np.quantile(np.rad2deg(ar),.95)>20 or np.quantile(dr,.95)>.6:continue
            candidates.append(dict(indices=ids,endpoints=[order[refs[a]],order[refs[b]]],
                max_angle_deg=float(np.rad2deg(ar).max()),p95_angle_deg=float(np.quantile(np.rad2deg(ar),.95)),
                p95_translation_normalized=float(np.quantile(dr,.95)),span=[refs[a],refs[b]]))
    assert len(candidates)>=paths,f'Only {len(candidates)} geometrically eligible paths'
    selected=[];usage=np.zeros(n)
    for _ in range(paths):
        # Maximize additional physical-camera coverage, then reduce reuse/length.
        choice=min(candidates,key=lambda p:(-sum(usage[p['indices']]==0),float(usage[p['indices']].mean()),len(p['indices']),p['span']))
        selected.append(choice);usage[choice['indices']]+=1;candidates.remove(choice)
    return dict(sparse_indices=[order[k] for k in refs],paths=selected,
                unique_camera_coverage=int((usage>0).sum()),camera_use_histogram=np.bincount(usage.astype(int)).tolist(),
                retained_capture_cameras=len(order),original_capture_cameras=n,
                ordering='acquisition order for DL3DV;16fixed-start greedy pose-distance candidates for legacy; longest continuous segment retaining>=80%',
                independence='8 trajectories per scene are correlated, not independent scenes',
                gates=dict(max_adjacent_angle_degrees=45,p95_adjacent_angle_degrees=20,p95_translation_normalized=.6))
