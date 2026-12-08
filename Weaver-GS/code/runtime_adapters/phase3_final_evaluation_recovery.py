"""Finish the interrupted evaluation of one exact, already trained 30k state."""
import ast
import copy
import json
import os
from pathlib import Path

JOB = '832009'
KIND = 'DIAGNOSED_MISSING_FINAL_EVALUATION'
SPEC = '7b9831c7429e2e73e6f902caaeb0afe30369545ecb2772ad32ca676f8df858f7'
TASK = 'main/669c36225b273e22ce08364f166dce910b708d7abd89e58463a15d2790b534d5/3/recon/QSS_Frame'
CHECKPOINT_SHA = 'c5ef2eb122022c5ca6d14402c5a479eab8eceabce2944011977fb57421f293ce'

def validate(job, evidence):
    a = evidence['allocation']
    if (job['job_id'] != JOB or job['formal_task_id'] != TASK or job['spec']['sha256'] != SPEC
            or (a['job_id'], a['state'], a['exit_code']) != (JOB, 'FAILED', '1:0')
            or evidence['checkpoint']['sha256'] != CHECKPOINT_SHA
            or evidence.get('progress') != 30000 or not evidence.get('terminal_evaluation_missing')
            or not evidence.get('exact_restore_pass')):
        raise ValueError('Not the diagnosed terminal evaluation incident')

def inspect_files(job, evidence, case, err):
    text = err.read_text(errors='replace')
    if not all(s in text for s in ('FileNotFoundError', '/evaluation/30000/complete.json', 'in pointer')):
        raise ValueError('Terminal evaluation traceback changed')
    if (case/'evaluation/30000/complete.json').exists() or (case/'complete.json').exists():
        raise ValueError('Completion appeared; reconcile instead of resubmitting')
    for i in (7000, 17000, 27000):
        r = json.loads((case/'evaluation'/str(i)/'complete.json').read_text())
        if r['status'] != 'PASS' or r['iteration'] != i:
            raise ValueError('Earlier evaluation missing')
    restores = [json.loads(p.read_text()) for p in (case/'restores').glob(JOB+'_*.json')]
    if len(restores) != 1 or restores[0]['iteration'] != 30000 or not restores[0].get('gaussian_adam_rng_loaders_cache_exact'):
        raise ValueError('Original exact terminal restore missing')
    evidence.update(sha256_verified=False, spec_sha256_verified=True,
        checkpoint_validation='REQUIRED_IN_ALLOCATION', progress=30000,
        terminal_evaluation_missing=True, exact_restore_pass=True)
    validate(job, evidence)

def transform(source):
    original = ast.parse(source); tree = copy.deepcopy(original)
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    positions = [i for i,n in enumerate(run.body) if isinstance(n, ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=='evaluations' for t in n.targets)]
    if len(positions) != 1: raise ValueError('Native terminal receipt boundary changed')
    pos = positions[0]
    additions = ast.parse('from phase3_final_evaluation_recovery import finish\nfinish(runtime, manager, plan, output, evaluate)').body
    run.body[pos:pos] = additions
    inverse=copy.deepcopy(tree)
    inv=next(n for n in inverse.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    del inv.body[pos:pos+len(additions)]
    if ast.dump(inverse)!=ast.dump(original): raise ValueError('Training statements changed')
    return ast.unparse(ast.fix_missing_locations(tree))

def finish(runtime, manager, plan, output, evaluate):
    if (output/'evaluation/30000/complete.json').exists(): return
    path=os.environ.get('QSS_PHASE3_RECOVERY_EVIDENCE')
    if not path: return  # Unrelated tasks retain their original fail-closed behavior.
    recovery=json.loads(Path(path).read_text())
    if recovery['kind']!=KIND: return
    validate(recovery['previous'],recovery['evidence'])
    from scripts.gsfixer_reproduction_20261012.runtime.state import capture_gaussians,rng_state
    from scripts.gsfixer_multimode_reconstruction_20261023.common import equal_state
    from scale399_qss import atomic_json
    import torch
    if runtime.state['iteration']!=30000: raise ValueError('Not a terminal state')
    restores=[json.loads(p.read_text()) for p in (output/'restores').glob(os.environ['SLURM_JOB_ID']+'_*.json')]
    if (len(restores)!=1 or restores[0]['checkpoint']!=recovery['evidence']['checkpoint']
            or not restores[0].get('gaussian_adam_rng_loaders_cache_exact')):
        raise ValueError('New allocation must first restore the exact diagnosed checkpoint')
    before=copy.deepcopy(capture_gaussians(manager.scene.gaussians)); rng=rng_state()
    updates=runtime.state['optimizer_updates']
    with torch.no_grad(): evaluate(manager,plan,output,30000,runtime.latest)
    if (updates!=runtime.state['optimizer_updates'] or not equal_state(before,capture_gaussians(manager.scene.gaussians))
            or not equal_state(rng,rng_state())):
        raise ValueError('Evaluation changed training state')
    atomic_json(output/'terminal_evaluation_recovery.json',dict(status='PASS',job=os.environ['SLURM_JOB_ID'],
        previous=JOB,iteration=30000,extra_optimizer_updates=0,gaussian_adam_rng_exact=True,
        restored_checkpoint=recovery['evidence']['checkpoint'],evaluation_checkpoint=runtime.latest))
