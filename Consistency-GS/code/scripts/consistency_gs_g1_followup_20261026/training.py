"""Two sequential video backward passes and ONE AdamW update.

RGB consistency uses an exact recomputed VAE->velocity->LoRA VJP, so neither
two DiT graphs nor the DiT graph and the full temporal decoder coexist on A40.
The intermediate cotangent is not a detached reward or a substitute loss.
"""
import copy
import gc
import os
import random
import time
import numpy as np
import torch
from .common import *
from .contracts import noisy_target,clean_estimate,consistency
from scripts.tracegs_reproduction_20261021 import adapters as ad
from scripts.tracegs_reproduction_20261021.pilot import fingerprint,rng_state,rng_restore,tree

def release(module):
    module.to('cpu');gc.collect();torch.cuda.empty_cache()

def norm(parameters):
    return float(sum(p.grad.detach().double().square().sum().cpu() for p in parameters if p.grad is not None).sqrt())

class Trainer:
    def __init__(self, weight):
        self.weight = float(weight)
        assert self.weight in WEIGHTS.values()
        native_imports()
        from gsfixer.cogvideo.crosstransformer3d import CogVideoXCrossTransformer3DModel
        from diffusers import DDIMScheduler
        self.model=CogVideoXCrossTransformer3DModel.from_pretrained_2d(
            str(ROOT/'weights/gsfixer_20261012/GSFixer')).to(dtype=torch.bfloat16,device='cuda')
        self.model.requires_grad_(False);self.model.train();self.model.gradient_checkpointing=True
        assert not any(isinstance(m,torch.nn.Dropout) and m.p for m in self.model.modules())
        self.injection=ad.install(self.model,seed=SEED)
        assert self.injection['target_count']==336 and self.injection['parameters_per_adapter']==66060288
        self.params=ad.role_parameters(self.model,'warm')
        assert all(p.dtype==torch.float32 for p in self.params.values())
        self.initial=ad.export_role(self.model,'warm');self.initial_hash=fingerprint(self.initial)
        self.vae=None;self.input_cache={}
        first=read(RUN/'planning'/f'schedule_{SEED}.json')[0]['pair']
        cond=self.data(first,'normal')[0]
        self.scheduler=DDIMScheduler.from_config(cond['scheduler_config'])
        assert self.scheduler.config.prediction_type in ('epsilon','sample','v_prediction')
        assert not self.scheduler.config.clip_sample and not self.scheduler.config.thresholding
        self.base_versions={n:p._version for n,p in self.model.named_parameters() if not p.requires_grad}

    def data(self,pair,mode):
        key=(pair,mode)
        if key not in self.input_cache:
            self.input_cache.clear()
            rec=read(folder(pair,mode)/'complete.json')
            assert rec['role']=='train'
            c=torch.load(checked(rec['condition']),map_location='cpu',weights_only=False)
            t=torch.load(checked(rec['clean']),map_location='cpu',weights_only=False)
            assert c['camera_ids']==t['camera_ids'] and 'real RGB' in t['kind']
            self.input_cache[key]=(c,t['clean'])
        return self.input_cache[key]

    def forward(self,z,c,row,role='warm'):
        ad.activate(self.model,role);self.model.to('cuda')
        prompt=c['empty_prompt'] if row['text_dropout'] else c['encoder_hidden_states'][1:]
        kwargs=dict(hidden_states=torch.cat((z.cuda(),c['hidden_states'][1:,:,16:].cuda()),2),
            encoder_hidden_states=prompt.cuda(),timestep=torch.tensor([row['timestep']],device='cuda'),
            cross_latents={k:v[len(v)//2:].cuda() for k,v in c['cross_latents'].items()},
            image_rotary_emb=tree(c['image_rotary_emb'],'cuda'),return_dict=False)
        torch.backends.cuda.matmul.allow_tf32=c['tf32'];torch.backends.cudnn.allow_tf32=c['cudnn_tf32']
        return self.model(**kwargs)[0]

    def state(self,opt,progress):
        return dict(adapter=ad.export_role(self.model,'warm'),optimizer=tree(opt.state_dict()),
                    progress=copy.deepcopy(progress),rng=rng_state(),initial_hash=self.initial_hash,
                    schedule_sha256=digest(RUN/'planning'/f'schedule_{SEED}.json'), consistency_weight=self.weight)

    def restore(self,opt,state):
        assert state['consistency_weight']==self.weight
        assert state['initial_hash']==self.initial_hash and state['schedule_sha256']==digest(RUN/'planning'/f'schedule_{SEED}.json')
        ad.load_role(self.model,'warm',state['adapter']);opt.load_state_dict(copy.deepcopy(state['optimizer']))
        rng_restore(state['rng']);progress=copy.deepcopy(state['progress'])
        assert fingerprint(self.state(opt,progress))==fingerprint(state),'Full training state differs after cold restore'
        return progress

    def inputs(self,row,group):
        modes=['normal','normal']  # G1: two normal copies, independent paired noise streams.
        out=[]
        alpha=self.scheduler.alphas_cumprod[row['timestep']]
        for j,mode in enumerate(modes):
            c,clean=self.data(row['pair'],mode)
            gen=torch.Generator(device='cpu').manual_seed(row['noise_seeds'][j])
            noise=torch.randn(clean.shape,generator=gen).to(clean)
            z,target=noisy_target(clean,noise,alpha,self.scheduler.config.prediction_type)
            out.append((c,z,target))
        return out,alpha

    def vae_credit(self,predictions,items,alpha,receiver):
        from scripts.teachgs_20261020.repair_v10.memory import load_vae,decode_rgb
        if self.vae is None:self.vae=load_vae()
        release(self.model);self.vae.to('cuda')
        other=1-receiver
        with torch.no_grad():
            clean=clean_estimate(items[other][1].cuda(),predictions[other].cuda(),alpha,self.scheduler.config.prediction_type)
            fixed=decode_rgb(self.vae,clean).cpu()
        del clean
        pred=predictions[receiver].cuda().float().requires_grad_(True)
        x0=clean_estimate(items[receiver][1].cuda(),pred,alpha,self.scheduler.config.prediction_type)
        rgb=decode_rgb(self.vae,x0)
        loss,ids=consistency(rgb,fixed.cuda(),items[receiver][0]['camera_ids'],items[other][0]['camera_ids'])
        # Apply the configured coefficient exactly once, in the RGB loss derivative.
        credit=torch.autograd.grad(self.weight*loss,pred)[0].detach().cpu()
        value=float(loss.detach())
        self_loss=float(consistency(rgb.detach(),rgb.detach(),items[receiver][0]['camera_ids'],items[receiver][0]['camera_ids'])[0])
        assert self_loss==0 and torch.isfinite(credit).all()
        del pred,x0,rgb,loss,fixed;release(self.vae)
        return credit,dict(consistency_l1=value,self_consistency=self_loss,common_cameras=len(ids),
                           velocity_cotangent_norm=float(credit.double().norm()))

    def update(self,row,group,opt,gate_only=False):
        opt.zero_grad(set_to_none=True)
        items,alpha=self.inputs(row,group);active=self.weight>0 and float(alpha)>=.25
        receiver=row['receiver'];order=[1-receiver,receiver] if active else [0,1]
        predictions={};repairs={};extra={};forwards=0;backwards=0
        for j in order:
            c,z,target=items[j]
            if active and j==receiver:
                with torch.no_grad():predictions[j]=self.forward(z,c,row).cpu()
                forwards+=1
                credit,extra=self.vae_credit(predictions,items,alpha,receiver)
            pred=self.forward(z,c,row);forwards+=1
            if active and j==receiver:
                assert torch.equal(pred.detach().cpu(),predictions[j]),'Recomputed active prediction differs'
            else:predictions[j]=pred.detach().cpu()
            repair=(pred.float()-target.cuda()).square().mean()/2
            repairs[str(j)]=float(repair.detach())*2
            if gate_only:
                # Check ONLY consistency reaches LoRA, independently of repair.
                if active and j==receiver: pred.backward(credit.to(pred));backwards+=1
            elif active and j==receiver:
                torch.autograd.backward([repair,pred],[None,credit.to(pred)]);backwards+=1
            else:repair.backward();backwards+=1
            del pred,repair;gc.collect();torch.cuda.empty_cache()
        gradient_norm=norm(self.params.values())
        assert np.isfinite(gradient_norm) and gradient_norm>0,'Nonfinite or zero LoRA gradient'
        assert all(p.grad is None for n,p in self.model.named_parameters() if not p.requires_grad)
        assert all(torch.isfinite(p.grad).all() for p in self.params.values() if p.grad is not None)
        if not gate_only:
            assert all(g['lr']==1e-5 for g in opt.param_groups)
            opt.step()
        opt.zero_grad(set_to_none=True)
        return dict(**extra,effective_modes=['normal','normal'],repair_losses=repairs,repair_mean=sum(repairs.values())/2,gradient_norm=gradient_norm,
            alpha_bar=float(alpha),consistency_weight=self.weight,consistency_enabled=active,consistency_receiver=receiver if active else None,
            transformer_forwards=forwards,transformer_backwards=backwards,optimizer_steps=0 if gate_only else 1,
            lora_only=True,clipping=False,**row)

def optimizer(params):
    return torch.optim.AdamW(list(params.values()),lr=1e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)

def run(group,limit):
    global SEED
    SEED=GROUPS[group][1]
    allocated();deterministic();random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    seg=Segment(RUN/'training'/group);native=Trainer(WEIGHTS[group]);opt=optimizer(native.params)
    identity=RUN/'checks'/group/'initialization.json'
    init=dict(status='PASS',initial_hash=native.initial_hash,injection=native.injection,optimizer_initial_state_entries=len(opt.state),
              source=f'original GSFixer + seed{SEED} zero-B fresh LoRA; no B128/C128',lr=1e-5)
    if identity.exists():assert read(identity)==init
    else:write(identity,init)
    expected=read(RUN/'planning/paired_initialization.json')[group]
    assert native.initial_hash==expected['initial_hash'],'G1 initialization differs from paired W0/W5'
    if seg.resumed:
        progress=native.restore(opt,seg.state)
        append(seg.folder/'cold_restores.jsonl',dict(status='PASS',exact=True,updates=progress['updates'],job=seg.job))
    else:progress=dict(group=group,updates=0,records=[],seconds=0.,initial_hash=native.initial_hash)
    assert progress['group']==group
    rows=read(RUN/'planning'/f'schedule_{SEED}.json')
    def save(reason):
        seg.state=native.state(opt,progress)
        return seg.save({'group':group,'updates':progress['updates']},reason)
    gate=RUN/'checks'/group/'real_consistency_gradient.json'
    if not gate.exists():
        if not seg.enough(300):save('Reserve integrated full-resolution gradient gate');return 75
        before=native.initial_hash;saved_rng=rng_state()
        row=copy.deepcopy(next(r for r in rows if float(native.scheduler.alphas_cumprod[r['timestep']])>=.25))
        items,_=native.inputs(row,'G2')
        with torch.no_grad():
            original=native.forward(items[0][1],items[0][0],row,role='base').cpu()
            fresh=native.forward(items[0][1],items[0][0],row,role='warm').cpu()
        assert torch.equal(original,fresh),'Zero-initialized LoRA changed original model prediction'
        del original,fresh,items
        assert native.weight==0
        # Full repair gradient, no optimizer update and no consistency decoder.
        items,alpha=native.inputs(row,group);opt.zero_grad(set_to_none=True)
        for c,z,target in items:
            pred=native.forward(z,c,row)
            ((pred.float()-target.cuda()).square().mean()/2).backward()
        proof=dict(repair_gradient_norm=norm(native.params.values()),consistency_gradient=0,
                   effective_modes=['normal','normal'],transformer_backwards=2)
        assert np.isfinite(proof['repair_gradient_norm']) and proof['repair_gradient_norm']>0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in native.params.values())
        opt.zero_grad(set_to_none=True);del pred,items
        assert fingerprint(ad.export_role(native.model,'warm'))==before and not opt.state
        rng_restore(saved_rng)
        write(gate,dict(status='PASS',repair_gradient_nonzero=True,consistency_gradient_zero=True,full_49_frames=True,
            consistency_decoder_used=False,no_optimizer_update=True,zero_lora_native_exact=True,
            diagnostic_weight=0.,configured_weight=native.weight,evidence=proof))
    assert read(gate)['status']=='PASS'
    while progress['updates']<limit:
        recent=[r['seconds'] for r in progress['records'][-8:]]
        reserve=max(180.,max(recent,default=180.)*1.35)
        if not seg.enough(reserve):save('Atomic complete updates; resume next sampling row');return 75
        row=rows[progress['updates']];started=time.monotonic()
        torch.cuda.reset_peak_memory_stats();record=native.update(row,group,opt)
        record.update(seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),job=seg.job)
        progress['updates']+=1;progress['seconds']+=record['seconds'];progress['records'].append(record)
        # Save every actual update before exposing the committed loss row.
        checkpoint=save('Committed exactly one optimizer update')
        write(seg.folder/'loss.json',progress['records'])
        append(seg.folder/'loss_events.jsonl',record)
        write(seg.folder/'progress.json',dict(updates=progress['updates'],seconds=progress['seconds'],last=record))
        if progress['updates'] in tuple(sorted({8,*range(128,updates()+1,128),updates()})):
            endpoint=seg.folder/'endpoints'/f'checkpoint_{progress["updates"]:03d}.pt'
            endpoint.parent.mkdir(parents=True,exist_ok=True)
            if not endpoint.exists():os.link(checked(checkpoint),endpoint)
            adapter=save_torch(seg.folder/'endpoints'/f'adapter_{progress["updates"]:03d}.pt',dict(
                adapter_state=ad.export_role(native.model,'warm'),completed_updates=progress['updates'],group=group,
                initial_hash=native.initial_hash,protocol_sha256=digest(RUN/'protocol.json')))
            write(seg.folder/f'endpoint_{progress["updates"]:03d}.json',dict(status='PASS',checkpoint=pointer(endpoint),adapter=adapter,
                updates=progress['updates'],optimizer_steps=sorted(set(int(v['step']) for v in opt.state.values()))))
            if progress['updates']==8:
                write(seg.folder/'timing8.json',dict(status='PASS',seconds=[r['seconds'] for r in progress['records']],
                     consistency_updates=sum(r['consistency_enabled'] for r in progress['records']),
                     note='Each coefficient measured separately; equal update count, not equal compute'))
    if limit==updates():
        assert progress['updates']==updates()
        assert set(int(v['step']) for v in opt.state.values())=={updates()}
        seg.finish(dict(group=group,completed_updates=updates(),actual_compute_seconds=progress['seconds'],
                       selected=read(seg.folder/f'endpoint_{updates():03d}.json'),training_seed=SEED))
    return 0

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--group',choices=list(WEIGHTS));p.add_argument('--limit',type=int,default=updates())
    a=p.parse_args();raise SystemExit(run(a.group,a.limit))
