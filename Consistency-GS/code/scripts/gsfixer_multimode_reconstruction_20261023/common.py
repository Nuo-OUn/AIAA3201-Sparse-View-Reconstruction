"""Small, model-free helpers; old experiment files are read-only inputs."""
import hashlib
import json
from pathlib import Path
from .controller import ROOT, DEFAULT_RUN as RUN, read, write, digest, utc

OLD = ROOT / 'runs/gsfixer_multimode_20261023'
SOURCE = OLD / 'a800_evaluation_v1'
SCENES = ['S2-kitchen', 'S2-KITTI360-0000-0128-0367']

def pointer(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size)

def checked(ptr):
    p = Path(ptr['path'])
    assert p.stat().st_size == ptr['bytes'] and digest(p) == ptr['sha256'], str(p)
    return p

def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()

def equal_state(a, b):
    """Compare tensor values AND container metadata, without numerical tolerance."""
    import torch
    import numpy as np
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a,b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal_state(a[k],b[k]) for k in a)
    if isinstance(a, (list,tuple)):
        return type(a) is type(b) and len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return type(a) is type(b) and a == b

def case_assignment(tasks):
    groups = [(s,seed) for s in SCENES for seed in (42,2026)]
    lanes = {}
    for i,(scene,seed) in enumerate(groups):
        selected = [x for x in tasks if x['pair']==scene+'__p0' and x['seed']==seed]
        assert len(selected)==9 and len({(x['model'],x['mode']) for x in selected})==9
        selected.sort(key=lambda x: (['normal','reverse','nonuniform'].index(x['mode']),x['model']))
        lanes[str(i)] = [x['task'] for x in selected]
        if seed == 42:
            lanes[str(i)].insert(0, scene+'__REAL_ONLY')
    flat=sum(lanes.values(),[])
    assert len(flat)==len(set(flat))==38
    return lanes
