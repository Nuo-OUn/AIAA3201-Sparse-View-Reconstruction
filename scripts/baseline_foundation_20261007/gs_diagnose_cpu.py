"""Explain frozen failures from saved tensors only; never change acceptance tests."""
import json
from pathlib import Path
import sys
import torch

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"runs/baseline_foundation_20261007/gs_foundation"
NAMES=["_xyz","_features_dc","_features_rest","_scaling","_rotation","_opacity"]
CAPTURE_INDEX={name:i+1 for i,name in enumerate(NAMES)}
GROUP_NAMES={"xyz":"_xyz","f_dc":"_features_dc","f_rest":"_features_rest","scaling":"_scaling","rotation":"_rotation","opacity":"_opacity"}


def read(path):return json.loads(path.read_text())
def load(suite,arm,name):return torch.load(BASE/f"{suite}_{arm}/observer"/name,map_location="cpu",weights_only=False)
def diff(a,b):
    if a.shape!=b.shape:return dict(shape_a=list(a.shape),shape_b=list(b.shape))
    d=(a.double()-b.double()).abs()
    return dict(max_abs=float(d.max()),rmse=float(d.square().mean().sqrt()),exact=torch.equal(a,b),different=int((d>0).sum()))


def first_event_difference(a,b):
    for x,y in zip(a,b):
        if tuple(x[k] for k in ("iteration","method","before","after"))!=tuple(y[k] for k in ("iteration","method","before","after")):
            return dict(a=x,b=y)
    return None


def main():
    report={"scope":"CPU post-hoc root-cause evidence; original FAIL and thresholds unchanged","suites":[]}
    for suite in ["p1","p3"]:
        traces={arm:read(BASE/f"{suite}_{arm}/observer/trace.json") for arm in ["native","continuous","resumed"]}
        snapshots={arm:{key:load(suite,arm,key+".pth") for key in ["initial_0000","backward_0001","post_0001"]} for arm in traces}
        info=dict(suite=suite,pairs=[],arms=[])
        for left,right in [("continuous","native"),("continuous","resumed")]:
            a,b=snapshots[left],snapshots[right]
            first_batch=[load(suite,arm,"first_batch.pth") for arm in [left,right]]
            item=dict(left=left,right=right,
                      camera_batch={key:diff(first_batch[0][key],first_batch[1][key]) for key in ["RGB","world_view","full_projection","camera_center","prediction"]},
                      initial_parameters={name:diff(a['initial_0000']['gaussians'][i+1],b['initial_0000']['gaussians'][i+1]) for i,name in enumerate(NAMES)},
                      gradients={name:diff(a['backward_0001']['gradients'][name],b['backward_0001']['gradients'][name]) for name in NAMES},
                      post_step1_parameters={name:diff(a['post_0001']['gaussians'][i+1],b['post_0001']['gaussians'][i+1]) for i,name in enumerate(NAMES)},
                      first_density_difference=first_event_difference(traces[left]['events'],traces[right]['events']),
                      first_loss_differences=[dict(iteration=x['iteration'],a=x['loss'],b=y['loss'],delta=abs(x['loss']-y['loss'])) for x,y in zip(traces[left]['rows'][:5],traces[right]['rows'][:5])])
            info['pairs'].append(item)
        for arm,s in snapshots.items():
            initial=s['initial_0000']['gaussians'];post=s['post_0001']['gaussians'];back=s['backward_0001']
            group_params=[];parameters={}
            for group in post[10]['param_groups']:
                name=GROUP_NAMES[group['name']];p=torch.nn.Parameter(initial[CAPTURE_INDEX[name]].clone())
                p.grad=back['gradients'][name].clone();parameters[name]=p
                group_params.append({**{k:v for k,v in group.items() if k!='params'},'params':[p]})
            opt=torch.optim.Adam(group_params,lr=0.,eps=1e-15)
            opt.step()
            replay={name:diff(p.detach(),post[CAPTURE_INDEX[name]]) for name,p in parameters.items()}
            rg=back['gradients']['_rotation'];rot_group=next(g for g in post[10]['param_groups'] if g['name']=='rotation')
            eps=rot_group['eps'];sc=initial[4]
            info['arms'].append(dict(arm=arm,initial_scale_axes_exact_equal=bool(torch.equal(sc[:,0],sc[:,1]) and torch.equal(sc[:,1],sc[:,2])),
                                     rotation_gradient_max_abs=float(rg.abs().max()),rotation_gradient_nonzero=int((rg!=0).sum()),
                                     rotation_gradient_abs_above_adam_eps=int((rg.abs()>eps).sum()),rotation_lr=rot_group['lr'],adam_eps=eps,
                                     replay_CPU_Adam_vs_saved_GPU=replay))
        result=read(BASE/f'{suite}_comparison.json')
        info['original_checks']={k:v['passed'] for k,v in result['checks'].items()}
        report['suites'].append(info)
    target=BASE/'failure_cpu_diagnosis.json'
    with target.open('x') as f:json.dump(report,f,indent=2)
    for s in report['suites']:
        print(s['suite'])
        for p in s['pairs']:
            print(p['left'],p['right'],'RGB/proj',p['camera_batch']['prediction'],p['camera_batch']['full_projection'],
                  'rotgrad',p['gradients']['_rotation'],'rotationupdate',p['post_step1_parameters']['_rotation'],
                  'firstdensity',p['first_density_difference'])
        for a in s['arms']:
            print(a['arm'],'isotropic',a['initial_scale_axes_exact_equal'],'rotationgrad',a['rotation_gradient_max_abs'],'eps',a['adam_eps'],
                  'CPUrotationreplay',a['replay_CPU_Adam_vs_saved_GPU']['_rotation'])


if __name__=='__main__':main()
