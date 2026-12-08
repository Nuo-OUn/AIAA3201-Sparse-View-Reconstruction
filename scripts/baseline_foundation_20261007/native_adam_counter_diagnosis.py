"""CPU proof that native topology rebinding skips that call's Adam update."""
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/selective_rerun/native_adam_counter_diagnosis'


def main():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    source = ROOT / 'vendor/gaussian-splatting/scene/gaussian_model.py'
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'GaussianModel')
    functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('cat_tensors_to_optimizer', '_prune_optimizer')]
    assert len(functions) == 2
    scope = {'torch': torch, 'nn': nn}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), scope)
    groups = ('xyz', 'f_dc', 'f_rest', 'scaling', 'rotation', 'opacity')
    results = []
    for operation in ('control', 'empty_native_cat', 'identity_native_prune', 'native_two_cats_then_identity_prune'):
        params = [{'name': n, 'params': [nn.Parameter(torch.ones((3, 2)))], 'lr': .001} for n in groups]
        optimizer = torch.optim.Adam(params, lr=.001, eps=1e-15)
        owner = SimpleNamespace(optimizer=optimizer)
        for group in optimizer.param_groups:
            group['params'][0].sum().backward()
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group['params'][0].sum().backward()
        assert all(g['params'][0].grad is not None for g in optimizer.param_groups)
        before = {g['name']: {'step': float(optimizer.state[g['params'][0]]['step']), 'parameter': g['params'][0].detach().clone()} for g in optimizer.param_groups}
        if operation in ('empty_native_cat', 'native_two_cats_then_identity_prune'):
            scope['cat_tensors_to_optimizer'](owner, {n: torch.empty((0, 2)) for n in groups})
        if operation == 'native_two_cats_then_identity_prune':
            scope['cat_tensors_to_optimizer'](owner, {n: torch.empty((0, 2)) for n in groups})
        if operation in ('identity_native_prune', 'native_two_cats_then_identity_prune'):
            scope['_prune_optimizer'](owner, torch.ones(3, dtype=torch.bool))
        grad_present = {g['name']: g['params'][0].grad is not None for g in optimizer.param_groups}
        optimizer.step()
        after = {g['name']: {'step_before': before[g['name']]['step'], 'step_after': float(optimizer.state[g['params'][0]]['step']),
                            'gradient_present_before_optimizer_call': grad_present[g['name']],
                            'parameter_changed': not torch.equal(before[g['name']]['parameter'], g['params'][0].detach())} for g in optimizer.param_groups}
        expected = 2 if operation == 'control' else 1
        assert all(v['step_after'] == expected and v['gradient_present_before_optimizer_call'] == (operation == 'control') and v['parameter_changed'] == (operation == 'control') for v in after.values())
        results.append({'operation': operation, 'groups': after, 'PASS': True})
    commit = subprocess.check_output(['git', '-C', str(source.parents[1]), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == '54c035f7834b564019656c3e3fcc3646292f727d'
    old_failure = ROOT / 'runs/baseline_foundation_20261007/selective_rerun/postrun_v2/summary.json'
    report = {'status': 'PASS_CONFIRMED_VALIDATOR_COUNTER_ASSUMPTION_ERROR', 'created_at': datetime.now(timezone.utc).isoformat(),
              'vendor_commit': commit, 'vendor_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'methods_executed_unmodified_on_CPU': ['GaussianModel.cat_tensors_to_optimizer', 'GaussianModel._prune_optimizer'],
              'results': results, 'prior_validation_failure_sha256': hashlib.sha256(old_failure.read_bytes()).hexdigest(),
              'root_cause': 'The prior checker incorrectly equated optimizer.step() calls with per-parameter Adam updates. Native density control replaces nn.Parameter after backward, so replacement gradients are None for that iteration. Adam preserves state step but skips its increment. This occurs even for empty concat or identity prune.',
              'current_locked_schedule': {'R0_optimizer_calls': 7000, 'R0_density_rebindings': 65, 'R0_parameter_updates': 6935,
                                          'each_R1_R2_optimizer_calls': 3000, 'each_density_rebindings': 30, 'each_parameter_updates': 2970,
                                          'R1_parameter_step': 9905, 'R2_parameter_step': 12875},
              'project_change_needed': False, 'reporting_requirement': 'Report optimizer calls and effective per-parameter Adam increments separately; retain original raw training_status.optimizer_updates field as recorded.',
              'GPU_used': False, 'scientific_outputs_modified': False}
    OUT.mkdir(exist_ok=False)
    with (OUT / 'summary.json').open('x') as handle:
        json.dump(report, handle, indent=2);handle.write('\n')
    print(json.dumps({'status': report['status'], 'four_CPU_cases': len(results), 'expected_per_round_Adam_increments': 2970}))


if __name__ == '__main__':
    main()
