"""Two-video repair + true-GT perceptual VJP + unchanged one-sided RGB consistency.

The RGB loss sees a differentiable full-video VAE output. Memory is bounded by
recomputing the identical DiT output and propagating its exact VJP into LoRA;
the boundary is checked exactly, not used as a detached training objective.
"""
import copy, gc, os, random, time
import numpy as np
import torch
from .common import *
from .contracts import clean_estimate, consistency
from .perceptual import VGGFeatures,select_mu
from scripts.gsfixer_multimode_high_weights_20261024 import training as base
from scripts.tracegs_reproduction_20261021 import adapters as ad
from scripts.tracegs_reproduction_20261021.pilot import fingerprint,rng_state,rng_restore,tree
from scripts.gsfixer_multimode_20261023.data_gpu import real_rgb
release=base.release
norm=base.norm
optimizer=base.optimizer

class Trainer(base.Trainer):
    def __init__(self,group,mu=1.):
        self.group=group;self.seed=GROUPS[group]['seed'];self.mu=float(mu)
        # Isolated subprocess only; original module and files are not edited.
        base.RUN=RUN;base.SEED=self.seed;base.WEIGHTS=WEIGHTS;base.folder=folder
        super().__init__(GROUPS[group]['weight'])
        self.vgg=VGGFeatures();self.target_cache={}

    def gt(self,row,mode,ids):
        key=(row['pair'],mode)
        if key not in self.target_cache:
            self.target_cache.clear()
            plan=read(RUN/'planning/pairs'/f"{row['pair']}.json")
            assert plan['role']=='train'
            frames=plan['modes'][mode]
            assert [f['camera_id'] for f in frames]==ids
            assert all('real photograph' in f['gt_kind'] and f['source_split']=='train' for f in frames)
            self.target_cache[key]=torch.stack([real_rgb(f) for f in frames])
        return self.target_cache[key]

    def state(self,opt,progress):
        return dict(adapter=ad.export_role(self.model,'warm'),optimizer=tree(opt.state_dict()),
                    progress=copy.deepcopy(progress),rng=rng_state(),initial_hash=self.initial_hash,
                    schedule_sha256=digest(schedule_path(self.group)),consistency_weight=self.weight,
                    training_seed=self.seed,mu=self.mu,mu_sha256=digest(RUN/'calibration/mu.json'))

    def restore(self,opt,state):
        assert state['consistency_weight']==self.weight and state['training_seed']==self.seed
        assert state['initial_hash']==self.initial_hash and state['schedule_sha256']==digest(schedule_path(self.group))
        assert state['mu']==self.mu and state['mu_sha256']==digest(RUN/'calibration/mu.json')
        ad.load_role(self.model,'warm',state['adapter']);opt.load_state_dict(copy.deepcopy(state['optimizer']))
        rng_restore(state['rng']);progress=copy.deepcopy(state['progress'])
        assert fingerprint(self.state(opt,progress))==fingerprint(state)
        return progress

    def credits(self,predictions,items,alpha,row,components):
        from scripts.teachgs_20261020.repair_v10.memory import load_vae,decode_rgb
        if self.vae is None:self.vae=load_vae()
        release(self.model);self.vae.cuda();self.vgg.cuda()
        receiver=row['receiver'];fixed=None
        want_c='consistency' in components and self.weight>0
        want_p='perceptual' in components
        if want_c:
            with torch.no_grad():
                z=clean_estimate(items[1-receiver][1].cuda(),predictions[1-receiver].cuda(),alpha,self.scheduler.config.prediction_type)
                fixed=decode_rgb(self.vae,z).cpu()
            del z
        result={};evidence={};pvals=[];pnorm=[];cnorm=[]
        for j,mode in enumerate(('normal',row['augmentation'])):
            if not want_p and not(want_c and j==receiver):continue
            pred=predictions[j].cuda().float().requires_grad_(True)
            z=clean_estimate(items[j][1].cuda(),pred,alpha,self.scheduler.config.prediction_type)
            rgb=decode_rgb(self.vae,z) # no detach/no_grad on the receiving side
            assert tuple(rgb.shape)==(49,3,480,720) and rgb.requires_grad
            pc=torch.zeros_like(pred);cc=torch.zeros_like(pred)
            if want_p:
                gt=self.gt(row,mode,items[j][0]['camera_ids']).cuda()
                ploss=self.vgg(rgb,gt,list(range(1,48)))
                pc=torch.autograd.grad(ploss/2,pred,retain_graph=want_c and j==receiver)[0]
                pvals.append(float(ploss.detach()));pnorm.append(float(pc.double().norm()))
                del gt,ploss
            if want_c and j==receiver:
                closs,ids=consistency(rgb,fixed.cuda(),items[j][0]['camera_ids'],items[1-j][0]['camera_ids'])
                selfzero=consistency(rgb,rgb,items[j][0]['camera_ids'],items[j][0]['camera_ids'])[0]
                assert float(selfzero)==0
                cc=torch.autograd.grad(closs,pred)[0]
                evidence.update(consistency_l1=float(closs.detach()),common_cameras=len(ids),self_consistency=0.)
                cnorm.append(float(cc.double().norm()));del closs,selfzero
            credit=self.mu*pc+self.weight*cc
            assert torch.isfinite(credit).all()
            result[j]=credit.detach().cpu()
            del pred,z,rgb,pc,cc,credit;gc.collect();torch.cuda.empty_cache()
        if pvals:evidence['perceptual_l1']=sum(pvals)/2
        evidence.update(perceptual_output_gradient_norm=float(sum(x*x for x in pnorm)**.5),
                        consistency_output_gradient_norm=float(sum(x*x for x in cnorm)**.5))
        release(self.vae);release(self.vgg)
        return result,evidence

    def update(self,row,opt,components=('repair','perceptual','consistency'),step=True):
        opt.zero_grad(set_to_none=True);items,alpha=self.inputs(row,self.group)
        reliable=float(alpha)>=.25
        active=reliable and ('perceptual' in components or ('consistency' in components and self.weight>0))
        preds={};credits={};evidence={};fw=0;bw=0;repairs=[];repair_norm=[]
        if active:
            with torch.no_grad():
                for j,(c,z,target) in enumerate(items):preds[j]=self.forward(z,c,row).cpu();fw+=1
            credits,evidence=self.credits(preds,items,alpha,row,components)
        for j,(c,z,target) in enumerate(items):
            pred=self.forward(z,c,row);fw+=1
            if active:assert torch.equal(pred.detach().cpu(),preds[j]),'Recomputed DiT output differs'
            loss=(pred.float()-target.cuda()).square().mean()/2
            repairs.append(float(loss.detach())*2)
            repair_norm.append(float(((pred.detach().float()-target.cuda())/pred.numel()).double().norm()))
            outputs=[];gradients=[]
            if 'repair' in components:outputs.append(loss);gradients.append(None)
            if j in credits:outputs.append(pred);gradients.append(credits[j].to(pred))
            if outputs:torch.autograd.backward(outputs,gradients);bw+=1
            del pred,loss;gc.collect();torch.cuda.empty_cache()
        gnorm=norm(self.params.values()) if any(p.grad is not None for p in self.params.values()) else 0.
        assert all(np.isfinite(v) for v in repairs)
        assert all(np.isfinite(v) for v in evidence.values() if isinstance(v,(int,float)))
        assert np.isfinite(gnorm)
        if components!=('consistency',) or self.weight>0:assert gnorm>0
        assert all(p.grad is None for n,p in self.model.named_parameters() if not p.requires_grad)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.params.values())
        assert all(p.grad is None for p in self.vgg.parameters())
        if self.vae is not None:assert all(p.grad is None for p in self.vae.parameters())
        if step:
            assert all(g['lr']==1e-5 for g in opt.param_groups);opt.step()
            assert all(torch.isfinite(p).all() for p in self.params.values())
        record=dict(**row,**evidence,repair_losses=repairs,repair_mean=sum(repairs)/2,gradient_norm=gnorm,
            repair_output_gradient_norm=sum(x*x for x in repair_norm)**.5,gradient_space='LoRA total; component norms at DiT output',
            alpha_bar=float(alpha),perceptual_enabled=reliable and 'perceptual' in components,
            consistency_enabled=reliable and 'consistency' in components and self.weight>0,
            consistency_weight=self.weight,mu=self.mu,training_seed=self.seed,transformer_forwards=fw,transformer_backwards=bw,
            optimizer_steps=int(step),clipping=False)
        record['repair_weighted']=record['repair_mean']
        record['perceptual_weighted']=self.mu*evidence['perceptual_l1'] if 'perceptual_l1' in evidence else None
        record['consistency_weighted']=self.weight*evidence['consistency_l1'] if 'consistency_l1' in evidence else None
        opt.zero_grad(set_to_none=True)
        return record

def calibrate():
    allocated();deterministic();random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    seg=Segment(RUN/'calibration');native=Trainer('P0A',1.);opt=optimizer(native.params)
    rows=read(schedule_path('P0A'));chosen=[]
    for scene in TRAIN:
        chosen.append(next(r for r in rows if r['pair'].startswith(scene+'__') and float(native.scheduler.alphas_cumprod[r['timestep']])>=.25))
    old=seg.state.get('probes',[]) if seg.resumed else []
    for row in chosen[len(old):]:
        if not seg.enough(1000):seg.state=dict(probes=old);seg.save({'probes':len(old)},'Training-only calibration, no updates');return 75
        before=native.initial_hash;saved_rng=rng_state();start=time.monotonic()
        a=native.update(row,opt,components=('repair',),step=False)
        rng_restore(saved_rng)
        b=native.update(row,opt,components=('perceptual',),step=False)
        assert fingerprint(ad.export_role(native.model,'warm'))==before and not opt.state
        rng_restore(saved_rng)
        old.append(dict(pair=row['pair'],update=row['update'],timestep=row['timestep'],alpha_bar=a['alpha_bar'],
                        repair_lora_norm=a['gradient_norm'],perceptual_lora_norm=b['gradient_norm'],
                        perceptual_l1=b['perceptual_l1'],seconds=time.monotonic()-start))
        seg.state=dict(probes=old);seg.save({'probes':len(old)},'Completed calibration example; original LoRA unchanged')
    mu=select_mu(old);path=RUN/'calibration/mu.json'
    rec=dict(status='PASS',mu=mu,rule='min(.20*median(repair_norm/perc_norm),.50*min(repair_norm/perc_norm))',
        probes=old,training_only=True,optimizer_updates=0,initial_hash=native.initial_hash,
        schedule=pointer(schedule_path('P0A')),vgg=read(RUN/'planning/vgg.json'),protocol_sha256=digest(RUN/'protocol.json'))
    if path.exists():assert read(path)==rec, 'Frozen training-only coefficient cannot change'
    else:write(path,rec)
    seg.finish(dict(mu=pointer(path),probes=4,no_training_updates=True));return 0

def run(group,limit):
    allocated();deterministic();seed=GROUPS[group]['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    mu=read(RUN/'calibration/mu.json');assert mu['status']=='PASS' and mu['training_only']
    seg=Segment(RUN/'training'/group);native=Trainer(group,mu['mu']);opt=optimizer(native.params)
    init=dict(status='PASS',initial_hash=native.initial_hash,injection=native.injection,seed=seed,optimizer_initial_entries=0,
              mu=mu['mu'],mu_sha256=digest(RUN/'calibration/mu.json'),schedule=pointer(schedule_path(group)))
    if GROUPS[group]['replicate']=='A':assert native.initial_hash==read(REFERENCE/'report/results.json')['initial_hash']
    else:assert native.initial_hash!=read(REFERENCE/'report/results.json')['initial_hash']
    path=RUN/'checks'/group/'initialization.json'
    if path.exists():assert read(path)==init
    else:write(path,init)
    if seg.resumed:
        progress=native.restore(opt,seg.state);append(seg.folder/'cold_restores.jsonl',dict(status='PASS',exact=True,updates=progress['updates'],job=seg.job))
    else:progress=dict(group=group,updates=0,records=[],seconds=0.,initial_hash=native.initial_hash)
    def save(reason):
        seg.state=native.state(opt,progress);return seg.save({'group':group,'updates':progress['updates']},reason)
    rows=read(schedule_path(group));gate=RUN/'checks'/group/'gradient_gate.json'
    if not gate.exists():
        if not seg.enough(1000):save('Reserve integrated full-resolution gradient gate');return 75
        row=copy.deepcopy(next(r for r in rows if float(native.scheduler.alphas_cumprod[r['timestep']])>=.25))
        before=fingerprint(ad.export_role(native.model,'warm'));saved_rng=rng_state()
        items,_=native.inputs(row,group)
        with torch.no_grad():
            original=native.forward(items[0][1],items[0][0],row,role='base').cpu()
            fresh=native.forward(items[0][1],items[0][0],row,role='warm').cpu()
        assert torch.equal(original,fresh);del original,fresh,items
        torch.cuda.reset_peak_memory_stats()
        perceptual=native.update(row,opt,components=('perceptual',),step=False)
        rng_restore(saved_rng)
        consistent=native.update(row,opt,components=('consistency',),step=False)
        assert (consistent['gradient_norm']>0)==(native.weight>0)
        assert fingerprint(ad.export_role(native.model,'warm'))==before and not opt.state
        rng_restore(saved_rng)
        write(gate,dict(status='PASS',perceptual=perceptual,consistency=consistent,peak_bytes=torch.cuda.max_memory_allocated(),
            full_resolution=True,zero_lora_exact=True,no_optimizer_update=True,device=torch.cuda.get_device_name(0)))
    while progress['updates']<limit:
        recent=[r['seconds'] for r in progress['records'][-8:]]
        if not seg.enough(max(400.,max(recent,default=400.)*1.4)):save('Full optimizer update boundary');return 75
        row=rows[progress['updates']];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        record=native.update(row,opt);record.update(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),job=seg.job)
        progress['updates']+=1;progress['seconds']+=record['seconds'];progress['records'].append(record)
        checkpoint=save('Committed exactly one two-video update')
        write(seg.folder/'loss.json',progress['records']);append(seg.folder/'loss_events.jsonl',record)
        write(seg.folder/'progress.json',dict(updates=progress['updates'],seconds=progress['seconds'],last=record))
        u=progress['updates']
        if u>=8:
            cost={enabled:[r['seconds'] for r in progress['records'] if r['perceptual_enabled']==enabled] for enabled in (False,True)}
            remaining=[float(native.scheduler.alphas_cumprod[r['timestep']])>=.25 for r in rows[u:]]
            estimate=sum(float(np.mean(cost[x])) for x in remaining) if all(cost[x] for x in set(remaining)) else None
            write(seg.folder/'forecast.json',dict(utc=utc(),updates=u,remaining_updates=320-u,
                activation_counts={str(x):len(cost[x]) for x in cost},measured_seconds={str(x):float(np.mean(cost[x])) if cost[x] else None for x in cost},
                remaining_useful_training_seconds=estimate,remaining_with_overhead_range=None if estimate is None else [estimate,estimate*1.35],
                queue_wait='UNKNOWN',excludes_other_models_and_generation=True))
        if u in (8,128,256,320):
            endpoint=seg.folder/'endpoints'/f'checkpoint_{u:03d}.pt';endpoint.parent.mkdir(parents=True,exist_ok=True)
            if not endpoint.exists():os.link(checked(checkpoint),endpoint)
            adapter=save_torch(seg.folder/'endpoints'/f'adapter_{u:03d}.pt',dict(adapter_state=ad.export_role(native.model,'warm'),
                completed_updates=u,group=group,training_seed=seed,mu=mu['mu'],initial_hash=native.initial_hash,protocol_sha256=digest(RUN/'protocol.json')))
            write(seg.folder/f'endpoint_{u:03d}.json',dict(status='PASS',checkpoint=pointer(endpoint),adapter=adapter,updates=u,
                optimizer_steps=sorted(set(int(v['step']) for v in opt.state.values()))))
            if u==8:write(seg.folder/'timing8.json',dict(status='PASS',seconds=[r['seconds'] for r in progress['records']],
                perceptual_updates=sum(r['perceptual_enabled'] for r in progress['records']),not_equal_compute=True))
    if limit==320:
        assert set(int(v['step']) for v in opt.state.values())=={320}
        seg.finish(dict(group=group,completed_updates=320,selected=read(seg.folder/'endpoint_320.json'),training_seed=seed,mu=mu['mu']))
    return 0

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--group',choices=list(GROUPS));p.add_argument('--limit',type=int,default=320);p.add_argument('--calibrate',action='store_true');a=p.parse_args()
    raise SystemExit(calibrate() if a.calibrate else run(a.group,a.limit))
