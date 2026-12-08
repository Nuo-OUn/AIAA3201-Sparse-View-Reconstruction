"""Official pretrained GSFixer: separate 63-case OOD baseline, no learned LoRA."""
from pathlib import Path
from scale399_qss import read,checked
from scale399_plan import digest
H=Path('/workspace/owner_a/exp/ConsistencyGS/qss_scale399_20261108')
ROOT=H/'experiments/official_gsfixer_ood_20261114'
METHOD='GSFixer_Official'
WALL=14400
REVISION='253dc3b6d83a6dcce03d6033c37ea02b83b6af27'

def policy():
    path=ROOT/'authorization.json'
    if not path.exists():return None
    p=read(path);body=dict(p);sha=body.pop('plan_sha256')
    if digest(body)!=sha or p['status']!='AUTHORIZED':raise ValueError('Official OOD authorization changed')
    if (p['method']!=METHOD or p['views']!=[6,3,9] or p['cases']!=63 or p['budget_gpu_hours']!=2600
        or p['case_wall_seconds']!=WALL or p['iterations']!=30000 or p['seed']!=43
        or p['official_weight_revision']!=REVISION or p['learned_adapter'] is not False
        or len(set(p['scenes']['mipnerf360']))!=9 or len(set(p['scenes']['nerfbusters']))!=12):
        raise ValueError('Unauthorized GSFixer scope')
    return p

def keys(p):
    return ['official_gsfixer20261114/ood/'+s+'/'+str(v) for v in p['views'] for ds in ('mipnerf360','nerfbusters') for s in p['scenes'][ds]]

def remaining():
    p=policy()
    if not p:return 0.
    expected=set(keys(p));done=set()
    for path in (ROOT/'verified').glob('*.json'):
        r=read(path)
        if (r['status']!='VERIFIED' or r['task_id'] not in expected or path.stem!=digest(r['task_id'])
            or r['allocation']['state']!='COMPLETED' or r['allocation']['exit_code']!='0:0'):
            raise ValueError('Invalid official baseline completion')
        done.add(r['task_id'])
    return (len(expected)-len(done))*WALL/3600

def budget_overrun_authorized(pool):
    """User removed the cost ceiling only for these already authorized additions."""
    path=H/'controller/supplemental_budget_override_20261114.json'
    if not path.exists():return False
    r=read(path);body=dict(r);sha=body.pop('authorization_sha256')
    if digest(body)!=sha or r['status']!='AUTHORIZED' or r['hard_cap_gpu_hours'] is not None:
        raise ValueError('Invalid supplemental budget instruction')
    p=policy()
    from paper_controls_policy import policy as control_policy
    cp=control_policy()
    if (not p or not cp or r['official_ood_plan_sha256']!=p['plan_sha256'] or r['paper_controls_plan_sha256']!=cp['plan_sha256']
        or r['authorized_pools']!=['official_ood','paper_controls'] or r['previous_reference_gpu_hours']!=2600):
        raise ValueError('Budget override does not match the exact authorized plans')
    return pool in r['authorized_pools']

def verify_endpoint(ep):
    p=policy()
    if not p or (ep.get('status'),ep.get('model'),ep.get('kind'),ep.get('updates'),ep.get('optimizer_steps')) != ('PASS','G0','official_gsfixer_pretrained',0,[]):
        raise ValueError('Expected unmodified official pretrained weights')
    if ep.get('learned_adapter') is not False or ep['plan_sha256']!=p['plan_sha256']:raise ValueError('Foreign official baseline')
    if ep['adapter']!=ep['official_weights'] or ep['checkpoint']!=ep['official_weights']:
        raise ValueError('Legacy identity slots must identify the official manifest, never fake LoRA')
    weights=read(checked(ep['official_weights']))
    if weights['kind']!='official_gsfixer_pretrained' or weights['official_revision']!=REVISION:raise ValueError('Wrong official checkpoint')
    return weights
