"""Own every restored tensor; immutable parent states must survive many trials.

PyTorch Adam normally retains its CPU step tensor on load. Passing a shared
dictionary therefore lets training mutate that dictionary, even when CUDA
parameters and moments were copied. Clone before the native restore, preserving
its exact device policy and optimizer implementation.
"""
import copy
import hashlib

def clone_state(state):
    return copy.deepcopy(state)

def optimizer_steps(state):
    opt = state['native'][10]
    return {g['name']:float(opt['state'][g['params'][0]]['step']) for g in opt['param_groups']}

def fingerprint(state):
    import torch
    h = hashlib.sha256()
    def visit(value):
        if torch.is_tensor(value):
            value = value.detach().cpu().contiguous()
            h.update(repr((str(value.dtype),tuple(value.shape))).encode())
            h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            h.update(b'dict')
            for key in sorted(value,key=repr):
                h.update(repr(key).encode());visit(value[key])
        elif isinstance(value, (tuple,list)):
            h.update(type(value).__name__.encode())
            for item in value:visit(item)
        else:
            h.update(repr(value).encode())
    visit(state)
    return h.hexdigest()

def owned_restore(gaussians, saved, args, device):
    from scripts.gsfixer_reproduction_20261012.runtime.state import restore_gaussians
    restore_gaussians(gaussians, clone_state(saved), args, device)
    source = saved['native'][10]
    for group in gaussians.optimizer.param_groups:
        original = next(g for g in source['param_groups'] if g['name']==group['name'])
        source_step = source['state'][original['params'][0]]['step']
        restored_step = gaussians.optimizer.state[group['params'][0]]['step']
        assert source_step.data_ptr()!=restored_step.data_ptr(), 'Aliased Adam counter'

def regression():
    """Actual torch Adam: repeated independent restores and a mid-trial restore."""
    import torch
    torch.manual_seed(931)
    p=torch.nn.Parameter(torch.tensor([.3,.7]))
    opt=torch.optim.Adam([p],lr=.02)
    p.grad=torch.tensor([.4,-.6]);opt.step()
    parent={'parameter':p.detach().clone(),'optimizer':clone_state(opt.state_dict())}
    original=fingerprint(parent);outcomes=[]
    for mode in ('continuous','other_trial','cold_resume','continuous_again'):
        q=torch.nn.Parameter(parent['parameter'].clone())
        active=torch.optim.Adam([q]);active.load_state_dict(clone_state(parent['optimizer']))
        for i in range(4):
            q.grad=torch.tensor([.1+i*.2,-.2+i*.1]);active.step();active.zero_grad()
            assert fingerprint(parent)==original
            if mode=='cold_resume' and i==1:
                mid={'p':q.detach().clone(),'optimizer':clone_state(active.state_dict())}
                q=torch.nn.Parameter(mid['p'].clone())
                active=torch.optim.Adam([q]);active.load_state_dict(clone_state(mid['optimizer']))
        outcomes.append(fingerprint({'p':q,'optimizer':active.state_dict()}))
        assert float(active.state[q]['step'])==5
    assert len(set(outcomes))==1
    return {'status':'PASS','actual_Adam':True,'independent_trial_repeats':4,
            'CPU_cold_restore_exact':True,'immutable_parent':True}
