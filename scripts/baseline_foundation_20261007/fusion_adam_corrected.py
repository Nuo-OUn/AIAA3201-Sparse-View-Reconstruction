"""Corrected independent fixed-gradient GPU Adam control; no fusion rerun."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import fusion_checks as base
OUT=ROOT/'runs/baseline_foundation_20261007/fusion/adam_corrected_v1'


def prepare():
    OUT.mkdir(parents=True,exist_ok=False)
    base.save(OUT/'criteria.json',{'purpose':'Close the invalid fixed-gradient reference fixture only; old fusion/repeat FAILs remain unchanged',
        'state_source':'Existing R0 checkpoint, loaded once per scene and deep-copied separately for each trial',
        'gradient':'One preconstructed CPU tensor per Gaussian parameter group: constant (group_index+1)*1e-4; same exact tensors supplied to both trials; this isolates Adam and is not a renderer gradient test',
        'iterations':[7001],'parameter_gate':'exact torch.equal','adam_state_gate':'exact torch.equal including step','source_payload_gate':'recursive byte digest unchanged before/after both restores and updates',
        'gradient_payload_gate':'recursive byte digest unchanged','no_old_result_mutation':True,
        'validator_sha256':base.sha(Path(__file__))})
    print(str(OUT))


def gpu():
    import torch
    import p4.train as train
    if not torch.cuda.is_available() or not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm GPU required')
    criterion=base.read(OUT/'criteria.json')
    if base.sha(Path(__file__))!=criterion['validator_sha256']:raise ValueError('validator identity changed')
    backend=train.load_backend();started=time.perf_counter();rows=[]
    def tree_digest(value):
        h=hashlib.sha256()
        def visit(x):
            if torch.is_tensor(x):
                t=x.detach().cpu().contiguous();h.update(str((t.dtype,tuple(t.shape))).encode());h.update(t.numpy().tobytes())
            elif isinstance(x,dict):
                for k in sorted(x,key=str):h.update(repr(k).encode());visit(x[k])
            elif isinstance(x,(list,tuple)):
                h.update(type(x).__name__.encode())
                for y in x:visit(y)
            else:h.update(repr(x).encode())
        visit(value);return h.hexdigest()
    def cpu(x):
        if torch.is_tensor(x):return x.detach().cpu().clone()
        if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return type(x)(cpu(v) for v in x)
        return x
    for scene in base.SCENES:
        path=ROOT/'runs/part3'/scene/'seed2026/R0/checkpoints/latest.pth'
        file_before=base.sha(path);payload=torch.load(path,map_location='cpu',weights_only=False);captured=payload['gaussians'];before=tree_digest(captured)
        names=['xyz','f_dc','f_rest','scaling','rotation','opacity']
        gradient={name:torch.full_like(captured[i+1],(i+1)*1e-4) for i,name in enumerate(names)}
        gradient_before=tree_digest(gradient);results=[];trial_steps=[]
        for trial in range(2):
            _,opts=train._reference_options(backend,SimpleNamespace(dataset=ROOT/'runs/part2'/scene/'sparse/dataset',output=OUT,iterations=13000,white_background=False))
            model=backend.GaussianModel(3)
            model._exposure=torch.nn.Parameter(torch.eye(3,4,device='cuda')[None].repeat(len(payload['camera_order']),1,1),requires_grad=False)
            model.pretrained_exposures=None
            model.restore(train._restore_gaussian_parameters(torch,copy.deepcopy(captured)),opts)
            before_steps={g['name']:float(model.optimizer.state[g['params'][0]]['step']) for g in model.optimizer.param_groups}
            model.update_learning_rate(7001)
            for group in model.optimizer.param_groups:group['params'][0].grad=gradient[group['name']].to('cuda').clone()
            model.optimizer.step();torch.cuda.synchronize()
            after_steps={g['name']:float(model.optimizer.state[g['params'][0]]['step']) for g in model.optimizer.param_groups}
            results.append(cpu(model.capture()));trial_steps.append({'before':before_steps,'after':after_steps})
            del model
        parameters=base.compare(torch,results[0][1:7],results[1][1:7]);adam=base.compare(torch,results[0][10],results[1][10])
        rows.append({'scene':scene,'checkpoint_sha256':file_before,'source_payload_before':before,'source_payload_after':tree_digest(captured),
                     'checkpoint_file_unchanged':base.sha(path)==file_before,'gradient_payload_unchanged':tree_digest(gradient)==gradient_before,
                     'parameter_comparison':parameters,'adam_comparison':adam,'trial_steps':trial_steps,
                     'step_increment_one_both':all(all(t['after'][k]==v+1 for k,v in t['before'].items()) for t in trial_steps)})
        del payload,captured,gradient,results;torch.cuda.empty_cache()
    passed=all(x['parameter_comparison']['exact'] and x['adam_comparison']['exact'] and x['source_payload_before']==x['source_payload_after'] and x['checkpoint_file_unchanged'] and x['gradient_payload_unchanged'] and x['step_increment_one_both'] for x in rows)
    base.save(OUT/'summary.json',{'status':'PASS' if passed else 'FAIL','scope':'Identical frozen gradient through independently restored native GaussianModel/Adam; not a new rendering or full training test',
        'prior_invalid_fixture':'fusion/repeat_v1/summary.json#/rows/*/frozen_gradient_adam_exact','rows':rows,'criteria_sha256':base.sha(OUT/'criteria.json'),'seconds':time.perf_counter()-started,'slurm_job_id':os.environ['SLURM_JOB_ID']})
    print(json.dumps({'status':'PASS' if passed else 'FAIL','seconds':time.perf_counter()-started}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('prepare','gpu'),required=True);a=p.parse_args()
    prepare() if a.mode=='prepare' else gpu()
