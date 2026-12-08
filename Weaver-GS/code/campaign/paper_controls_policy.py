"""Separately labelled, user-authorized selector controls on the frozen 6-view pool."""
from pathlib import Path
from scale399_qss import read
from scale399_plan import digest

H=Path('/workspace/owner_a/exp/ConsistencyGS/qss_scale399_20261108')
ROOT=H/'experiments/paper_controls_20261113'
VARIANTS={'FixedPool_Normal':None,'Random_SelectionSeed44':44,'Random_SelectionSeed45':45}
WALL=7200

def policy():
    p=ROOT/'authorization.json'
    if not p.exists():return None
    value=read(p);body=dict(value);sha=body.pop('plan_sha256')
    if digest(body)!=sha or value['status']!='AUTHORIZED':raise ValueError('Control authorization changed')
    if (value['variants']!=VARIANTS or value['views']!=[6] or len(value['scenes'])!=28
        or len(set(value['scenes']))!=28 or value['cases']!=84 or value['case_wall_seconds']!=WALL
        or value['budget_gpu_hours']!=2600 or value['generation_seed']!=43
        or value['optimizer_seed_unchanged'] is not True or value['regenerate_candidates'] is not False):
        raise ValueError('Unauthorized control scope')
    return value

def keys(p):
    return ['controls20261113/'+variant+'/main/'+scene+'/6' for variant in VARIANTS for scene in p['scenes']]

def remaining():
    p=policy()
    if not p:return 0.
    expected=set(keys(p));done=set()
    for path in (ROOT/'verified').glob('*.json'):
        r=read(path)
        if r['status']!='VERIFIED' or r['task_id'] not in expected or path.stem!=digest(r['task_id']):
            raise ValueError('Foreign control result')
        if r['allocation']['state']!='COMPLETED' or r['allocation']['exit_code']!='0:0':
            raise ValueError('Control result lacks Slurm success')
        done.add(r['task_id'])
    # Deliberately retain full per-case allowance until return verification.
    # Active wall is additionally reserved by the common phase3 ledger.
    return (len(expected)-len(done))*WALL/3600

def variant_for(key):
    p=policy()
    if p is None or key not in keys(p):raise ValueError('Control task not authorized')
    return key.split('/')[1]
