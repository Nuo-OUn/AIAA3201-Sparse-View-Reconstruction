"""Real serial/two-device gradient+Adam equivalence, then fresh-process cold check.

Runs inside each formal allocation before any scientific update is committed.
It never writes the actual training checkpoint or changes the sample schedule.
"""
import argparse,copy,os,time
import torch
from .. import training as n
from ..common import RUN,read,write,pointer,checked,utc
from .trainer import TwoDeviceTrainer,SerialTrainer,allocated

def compare(a,b,label):
    assert a.keys()==b.keys(),label
    square=den=maximum=0.
    for k,x in a.items():
        y=b[k];assert x.shape==y.shape and torch.isfinite(y).all(),(label,k)
        d=x.double()-y.double();square+=float(d.square().sum());den+=float(x.double().square().sum())
        maximum=max(maximum,float(d.abs().max()))
        assert torch.allclose(x,y,rtol=1e-4,atol=1e-7),(label,k,maximum)
    rel=(square/max(den,1e-60))**.5
    assert rel<=1e-4,(label,rel)
    return dict(relative_l2=rel,max_absolute=maximum)

def measured(t,opt,row,group,serial=False):
    gradients={};step=opt.step
    def capture(*args,**kwargs):
        gradients.update({k:p.grad.detach().cpu().clone() for k,p in t.params.items() if p.grad is not None})
        return step(*args,**kwargs)
    opt.step=capture
    for j in range(2):torch.cuda.synchronize(j)
    start=time.monotonic()
    try:
        record=SerialTrainer.update(t,row,group,opt) if serial else t.update(row,group,opt)
    finally:opt.step=step
    for j in range(2):torch.cuda.synchronize(j)
    return dict(record=record,seconds=time.monotonic()-start,gradient=gradients,
                adapter=n.ad.export_role(t.model,'warm'),optimizer=n.tree(opt.state_dict()))

def setup(group):
    allocated();n.deterministic();n.SEED=n.GROUPS[group][1]
    n.random.seed(n.SEED);n.np.random.seed(n.SEED);torch.manual_seed(n.SEED)
    t=TwoDeviceTrainer(0.);opt=n.optimizer(t.params)
    assert t.initial_hash==read(RUN/'planning/paired_initialization.json')[group]['initial_hash']
    return t,opt

def comparison(group):
    out=RUN/'parallel4_v1/gates'/group;out.mkdir(parents=True,exist_ok=True)
    t,opt=setup(group)
    start=t.state(opt,dict(updates=0,group=group))
    rows=read(RUN/'planning'/f'schedule_{n.SEED}.json')[:3]
    refs=[]
    for i,row in enumerate(rows):
        value=measured(t,opt,row,group,serial=True)
        file=out/f'serial_{i}.pt';torch.save(value,file);refs.append(pointer(file));del value
    t.restore(opt,start)
    evidence=[]
    for i,row in enumerate(rows):
        got=measured(t,opt,row,group);ref=torch.load(checked(refs[i]),map_location='cpu',weights_only=False)
        item=dict(update=i+1,gradient=compare(ref['gradient'],got['gradient'],'gradient'),
            adapter=compare(ref['adapter'],got['adapter'],'adapter'),
            serial_seconds=ref['seconds'],parallel_seconds=got['seconds'])
        assert ref['optimizer']['param_groups']==got['optimizer']['param_groups']
        assert ref['optimizer']['state'].keys()==got['optimizer']['state'].keys()
        for k in ref['optimizer']['state']:
            compare(ref['optimizer']['state'][k],got['optimizer']['state'][k],'Adam')
        for k in ('repair_mean','gradient_norm'):
            assert abs(ref['record'][k]-got['record'][k])<=1e-7+1e-4*abs(ref['record'][k]),k
        assert got['record']['transformer_backwards']==2 and got['record']['optimizer_steps']==1
        evidence.append(item);del got,ref
    state=t.state(opt,dict(updates=3,group=group))
    torch.save(state,out/'cold_state.pt')
    expected=measured(t,opt,read(RUN/'planning'/f'schedule_{n.SEED}.json')[3],group)
    expected.pop('gradient');torch.save(expected,out/'cold_expected.pt')
    write(out/'candidate.json',dict(status='PASS',utc=utc(),job_id=os.environ['SLURM_JOB_ID'],
        checks=evidence,full_resolution=True,gpu_count=2,scientific_updates_committed=0,
        speedup=sum(e['serial_seconds'] for e in evidence)/sum(e['parallel_seconds'] for e in evidence),
        cold_state=pointer(out/'cold_state.pt'),cold_expected=pointer(out/'cold_expected.pt'),
        serial_references=refs,protocol_sha256=n.digest(RUN/'protocol.json')))
    t.pool.shutdown(wait=True)

def cold(group):
    out=RUN/'parallel4_v1/gates'/group;candidate=read(out/'candidate.json')
    state=torch.load(checked(candidate['cold_state']),map_location='cpu',weights_only=False)
    expected=torch.load(checked(candidate['cold_expected']),map_location='cpu',weights_only=False)
    t,opt=setup(group);t.restore(opt,state)
    got=measured(t,opt,read(RUN/'planning'/f'schedule_{n.SEED}.json')[3],group)
    assert n.fingerprint(got['adapter'])==n.fingerprint(expected['adapter']),'Cold next adapter not exact'
    assert n.fingerprint(got['optimizer'])==n.fingerprint(expected['optimizer']),'Cold next Adam not exact'
    assert got['record']['repair_losses']==expected['record']['repair_losses']
    candidate.update(full_two_device_state_restore_exact=True,next_adapter_adam_bitwise_exact=True,cold_job_id=os.environ['SLURM_JOB_ID'],utc=utc())
    write(out/'complete.json',candidate);t.pool.shutdown(wait=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True,choices=list(n.WEIGHTS));p.add_argument('--phase',choices=['compare','cold'],required=True)
    a=p.parse_args();comparison(a.group) if a.phase=='compare' else cold(a.group)
