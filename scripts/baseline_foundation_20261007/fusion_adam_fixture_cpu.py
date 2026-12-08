"""Diagnose validator-only Adam state aliasing; no product/model GPU execution."""
from pathlib import Path
import copy
import json
import torch

ROOT = Path(__file__).resolve().parents[2]


def main():
    parameter = torch.nn.Parameter(torch.tensor([.2, .7]))
    optimizer = torch.optim.Adam([parameter], lr=.01, eps=1e-15)
    parameter.grad = torch.tensor([.03, -.04]);optimizer.step()
    stored_parameters = parameter.detach().clone()
    reference = copy.deepcopy(optimizer.state_dict())
    original_step = float(reference['state'][0]['step'])
    reused = copy.deepcopy(reference); flawed=[]; corrected=[]
    for _ in range(2):
        p = torch.nn.Parameter(stored_parameters.clone());o=torch.optim.Adam([p],lr=.01,eps=1e-15);o.load_state_dict(reused)
        before = float(o.state[p]['step']);shared=o.state[p]['step'].data_ptr()==reused['state'][0]['step'].data_ptr()
        p.grad=torch.tensor([.03,-.04]);o.step()
        flawed.append({'before':before,'after':float(o.state[p]['step']),'caller_state_step_after':float(reused['state'][0]['step']),'step_storage_aliases_supplied_state':shared})
    for _ in range(2):
        p=torch.nn.Parameter(stored_parameters.clone());o=torch.optim.Adam([p],lr=.01,eps=1e-15);o.load_state_dict(copy.deepcopy(reference))
        p.grad=torch.tensor([.03,-.04]);o.step();corrected.append((p.detach().clone(),copy.deepcopy(o.state_dict())))
    equal=torch.equal(corrected[0][0],corrected[1][0]) and torch.equal(corrected[0][1]['state'][0]['step'],corrected[1][1]['state'][0]['step'])
    summary={'status':'PASS' if equal and float(reference['state'][0]['step'])==original_step else 'FAIL','scope':'CPU Adam state-loading ownership regression for the validation fixture only; no replacement for GPU numerical controls',
             'torch_version':str(torch.__version__),'flawed_reuse':flawed,'corrected_deepcopy_parameter_and_step_exact':bool(equal),'pristine_caller_step_unchanged':float(reference['state'][0]['step'])==original_step,
             'affected_validation':'fusion/repeat_v1/summary.json#/rows/*/frozen_gradient_adam_exact',
             'disposition':'Invalid fixture: both trials restored the same object; optimizer.step mutates aliased CPU step tensors. Original FAIL preserved, must not be attributed to product implementation.',
             'product_path_distinction':'Actual train_stage calls torch.load freshly per stage; no reuse of the same loaded object across two reference trials.',
             'required_validator_fix':'Restore a deep copy or reload checkpoint independently for each fixed-gradient trial.'}
    p=ROOT/'runs/baseline_foundation_20261007/fusion/repeat_v1/adam_fixture_cpu.json'
    with p.open('x') as f:json.dump(summary,f,indent=2)
    print(json.dumps(summary))


if __name__=='__main__':main()
