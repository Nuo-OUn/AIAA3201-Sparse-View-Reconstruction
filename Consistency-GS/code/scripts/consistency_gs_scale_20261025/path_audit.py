"""Order static multiview photographs by geometry and measured SfM co-visibility.

These are constructed camera paths, NOT a claim that filenames form a video.
No RGB quality score is used. Nonuniform resampling follows each fixed path.
"""
import json, math, struct
from pathlib import Path
import numpy as np
from scripts.consistency_gs_scale_assets_20261025.audit_data import unpack
from scripts.gsfixer_multimode_20261023.contracts import modes

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/'runs/consistency_gs_scale_assets_20261025'
RAW=ROOT/'data/raw/consistency_gs_scale_20261025'

def observations(scene):
    rows={}
    with (RAW/scene/'sparse/0/images.bin').open('rb') as f:
        for _ in range(unpack(f,'Q')[0]):
            a=unpack(f,'idddddddi');name=bytearray()
            while True:
                b=f.read(1)
                if not b:raise ValueError('Truncated name')
                if b==b'\0':break
                name.extend(b)
            n=unpack(f,'Q')[0]
            obs=np.frombuffer(f.read(n*24),dtype=np.dtype([('x','<f8'),('y','<f8'),('id','<i8')])).copy()
            rows[a[0]]=dict(q=list(a[1:5]),t=list(a[5:8]),name=name.decode(),camera_id=a[8],obs=obs)
    return rows

def graph(scene):
    inv=json.loads((ASSETS/'camera_inventory'/f'{scene}.json').read_text())
    frames=inv['frames'];obs=observations(scene)
    tracks=[set(int(i) for i in obs[f['colmap_image_id']]['obs']['id'] if i>=0) for f in frames]
    rotations=np.array([np.array(f['w2c'])[:,:3] for f in frames])
    centers=np.array([f['camera_center'] for f in frames]);scale=np.linalg.norm(centers-centers.mean(0),axis=1).mean()
    distances=np.linalg.norm(centers[:,None]-centers[None],axis=-1)/scale
    cos=(np.einsum('aij,bij->ab',rotations,rotations)-1)/2
    angles=np.degrees(np.arccos(np.clip(cos,-1,1)))
    shared=np.array([[len(a&b) for b in tracks] for a in tracks])
    overlap=shared/np.maximum(1,np.minimum([len(s) for s in tracks],np.array([len(s) for s in tracks])[:,None]))
    return frames,obs,distances,angles,shared,overlap

def paths(scene,count=4):
    frames,obs,d,a,s,o=graph(scene);n=len(frames);ix=modes(65)
    # A geometrical admissibility gate, not a claim of dense video motion.
    valid=(a<=60)&(d<=1.2)&(s>=100)&(o>=.12)
    np.fill_diagonal(valid,False)
    cost=d+a/30+2*(1-o)
    candidates=[]
    previous_steps={}
    for j in range(1,65):
        previous={j-1}
        for name,ids in ix.items():
            if name!='reverse' and j in ids and ids.index(j)>0:previous.add(ids[ids.index(j)-1])
        previous_steps[j]=sorted(previous)
    for start in range(n):
        path=[start];unused=set(range(n))-{start}
        while len(path)<65:
            # Enforce all jumps actually present in normal/nonuniform sampling.
            j=len(path);previous=previous_steps[j]
            allowed=[v for v in unused if all(valid[path[k],v] for k in previous)]
            if not allowed:break
            # Deterministic nearest visible pose. No comparison with ground truth.
            nxt=min(allowed,key=lambda v:(cost[path[-1],v],v));path.append(nxt);unused.remove(nxt)
        if len(path)==65:
            edges=[(path[x],path[y]) for ids in ix.values() for x,y in zip(ids[:-1],ids[1:])]
            assert all(valid[x,y] for x,y in edges)
            candidates.append((sum(cost[x,y] for x,y in edges)/len(edges),path,edges))
    # Greedy traversal can strand itself even in a large connected component.
    # A bounded beam searches alternatives under IDENTICAL geometric gates.
    if len(candidates)<20:
        for start in np.linspace(0,n-1,min(n,64)).round().astype(int):
            beams=[(0.,[int(start)],{int(start)})]
            for j in range(1,65):
                expanded=[]
                for value,path,used in beams:
                    mask=valid[path[previous_steps[j]]].all(0) if isinstance(path,np.ndarray) else valid[[path[k] for k in previous_steps[j]]].all(0)
                    mask[list(used)]=False;allowed=np.flatnonzero(mask)
                    if not len(allowed):continue
                    ordered=sorted(allowed,key=lambda v:(cost[path[-1],v],int(v)))[:8]
                    for v in ordered:
                        expanded.append((value+float(cost[path[-1],v]),path+[int(v)],used|{int(v)}))
                beams=[];ends={}
                for row in sorted(expanded,key=lambda x:x[0]):
                    end=tuple(row[1][-3:])
                    if ends.get(end,0)>=2:continue
                    beams.append(row);ends[end]=ends.get(end,0)+1
                    if len(beams)==32:break
                if not beams:break
            for _,path,_ in beams:
                if len(path)!=65:continue
                edges=[(path[x],path[y]) for ids in ix.values() for x,y in zip(ids[:-1],ids[1:])]
                assert all(valid[x,y] for x,y in edges)
                candidates.append((sum(cost[x,y] for x,y in edges)/len(edges),path,edges))
    selected=[]
    while candidates and len(selected)<count:
        def ranking(candidate):
            score,path,_=candidate;views=set(path)
            overlap=max((len(views&set(r['indices']))/len(views|set(r['indices'])) for r in selected),default=0)
            return score+3*overlap,path
        score,path,edges=min(candidates,key=ranking)
        candidates.remove((score,path,edges))
        if any(len(set(path)-set(r['indices']))<10 for r in selected):continue
        selected.append(dict(indices=path,mean_pose_graph_cost=float(score),
            max_rotation_degrees=max(float(a[x,y]) for x,y in edges),
            max_center_jump_normalized=max(float(d[x,y]) for x,y in edges),
            min_shared_sfm_points=min(int(s[x,y]) for x,y in edges),
            min_track_overlap=min(float(o[x,y]) for x,y in edges)))
    if len(selected)!=count:raise ValueError(f'{scene}: {len(selected)}/{count} admissible 65-photo paths; do not duplicate scenes')
    return dict(scene=scene,status='PASS',path_kind='fixed geometry-ordered static multiview trajectory; not acquisition-time video',
                rules=dict(max_rotation_degrees=60,max_center_jump_normalized=1.2,min_shared_sfm_points=100,min_track_overlap=.12),
                no_rgb_score_used=True,paths=selected,diversity_rule='each new path has at least 10 cameras absent from every previously selected path')

if __name__=='__main__':
    import sys
    for scene in sys.argv[1:]:
        try:print(json.dumps(paths(scene),ensure_ascii=False))
        except Exception as e:print(scene,type(e).__name__,str(e))
