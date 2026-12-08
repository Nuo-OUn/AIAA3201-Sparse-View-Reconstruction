"""Real-backbone engineering gates; these are NOT TRACE-GS quality training.

The existing original GSFixer clip supplies actual full-size inputs and latent
targets. A DECLARED control perturbation exercises teacher/student derivatives
without pretending that an old sparse clip is a privileged dense reconstruction.
Formal training must instead pass contracts.validate_pair on real paired data.
"""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time
import traceback
import numpy as np
import torch
import torch.utils.checkpoint
from . import adapters as ad
from .objectives import mse, local_distillation, vp_noise_target, ddim_v_transition, sample_training_grid
from scripts.teachgs_20261020.controller import read, write, append, digest, utc

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/tracegs_reproduction_20261021'
STOP = False


def tree(value, device='cpu'):
    if torch.is_tensor(value): return value.detach().to(device).clone()
    if isinstance(value, dict): return {k: tree(v, device) for k, v in value.items()}
    if isinstance(value, list): return [tree(v, device) for v in value]
    if isinstance(value, tuple): return tuple(tree(v, device) for v in value)
    return copy.deepcopy(value)


def fingerprint(value):
    h = hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            x = v.detach().cpu().contiguous()
            h.update(str((str(x.dtype), tuple(x.shape))).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str): h.update(str(k).encode()); visit(v[k])
        elif isinstance(v, (tuple, list)):
            h.update(str(type(v)).encode())
            for x in v: visit(x)
        elif isinstance(v, np.ndarray):
            h.update(str((str(v.dtype),v.shape)).encode());h.update(v.tobytes())
        else: h.update(repr(v).encode())
    visit(value)
    return h.hexdigest()


def rng_state():
    return {'torch':torch.get_rng_state(), 'cuda':torch.cuda.get_rng_state_all(),
            'numpy':np.random.get_state(), 'python':random.getstate()}


def rng_restore(state):
    torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])
    np.random.set_state(state['numpy']);random.setstate(state['python'])


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise RuntimeError('Never overwrite checkpoint evidence: '+str(path))
    temp=path.with_suffix('.partial');torch.save(value,temp);os.replace(temp,path)
    return {'path':str(path.relative_to(RUN)), 'sha256':digest(path), 'bytes':path.stat().st_size,
            'role':'full_state'}


def checked(item):
    p=Path(item['path'])
    if not p.is_absolute():p=RUN/p
    if p.stat().st_size != item['bytes'] or digest(p)!=item['sha256']:
        raise RuntimeError('Input/checkpoint hash mismatch: '+str(p))
    return p


def compare(a,b,rtol=0.,atol=0.):
    delta=(a.float()-b.float()).abs()
    return {'pass':bool(torch.allclose(a,b,rtol=rtol,atol=atol)),
            'max_abs':float(delta.max()),'mean_abs':float(delta.mean()),'rtol':rtol,'atol':atol}


def norm(parameters, gradients=False):
    values=[p.grad if gradients else p.detach() for p in parameters.values()]
    return float(torch.stack([x.detach().double().square().sum() for x in values if x is not None]).sum().sqrt())


class Native:
    def __init__(self, scene):
        from scripts.teachgs_20261020.generator import native_imports
        native_imports()
        from gsfixer.cogvideo.crosstransformer3d import CogVideoXCrossTransformer3DModel
        from diffusers import DDIMScheduler
        self.fixture=read(RUN/'protocol.json')['fixtures'][scene]
        self.raw=torch.load(checked(self.fixture['condition']),map_location='cpu',weights_only=False)
        trajectories=torch.load(checked(self.fixture['trajectory']),map_location='cpu',weights_only=False)
        self.clean=trajectories[-1].cuda().to(torch.bfloat16);del trajectories
        for item in read(RUN/'planning/weight_manifest.json')['files']:
            stat=(ROOT/item['path']).stat()
            if stat.st_size!=item['bytes'] or stat.st_mtime_ns!=item['mtime_ns']:
                raise RuntimeError('Weight file changed after CPU SHA256 verification')
        self.model=CogVideoXCrossTransformer3DModel.from_pretrained_2d(
            str(ROOT/'weights/gsfixer_20261012/GSFixer')).to(device='cuda',dtype=torch.bfloat16)
        self.model.train(self.raw['transformer_training']);self.model.requires_grad_(False)
        if any(isinstance(m,torch.nn.Dropout) and m.p>0 for m in self.model.modules()):
            raise RuntimeError('Stochastic native dropout needs an explicit replay contract')
        torch.backends.cuda.matmul.allow_tf32=self.raw['tf32']
        torch.backends.cudnn.allow_tf32=self.raw['cudnn_tf32']
        torch.backends.cudnn.benchmark=self.raw['cudnn_benchmark']
        self.model.gradient_checkpointing=True
        self.scheduler=DDIMScheduler.from_config(self.raw['scheduler_config'])
        self.scheduler.set_timesteps(50)
        assert self.scheduler.config.prediction_type=='v_prediction'
        assert not self.scheduler.config.clip_sample
        assert torch.equal(self.scheduler.timesteps,self.raw['scheduler_timesteps'])
        self.control=self.raw['hidden_states'][1:,:,16:].cuda()
        self.prompt=self.raw['encoder_hidden_states'][1:].cuda()
        self.cross={k:v[len(v)//2:].cuda() for k,v in self.raw['cross_latents'].items()}
        self.rotary=tree(self.raw['image_rotary_emb'],'cuda')
        self.initial=self.raw['hidden_states'][1:,:,:16].cuda().clone()
        assert tuple(self.initial.shape)==(1,13,16,60,90)
        generator=torch.Generator(device='cpu').manual_seed(7403)
        perturb=torch.randn(self.control.shape,generator=generator).to(self.control)*.01
        # Deliberately synthetic derivative fixture, NOT a dense teacher input.
        self.teacher_control=self.control+perturb
        self.capture=None

    def forward(self,z,t,role,teacher=False,capture=True):
        ad.activate(self.model,role)
        prediction=self.model(hidden_states=torch.cat((z,self.teacher_control if teacher else self.control),dim=2),
                encoder_hidden_states=self.prompt,timestep=torch.tensor([t],device='cuda'),
                cross_latents=self.cross,image_rotary_emb=self.rotary,return_dict=False)[0]
        response=self.capture.take() if self.capture is not None else None
        if response is not None and tuple(response.shape)!=(1,17550,3072):
            raise RuntimeError('Unexpected pre-projection retrieval shape: '+str(response.shape))
        return prediction,response

    def transition(self,z,v,t,next_t):
        a=self.scheduler.alphas_cumprod[t]
        b=self.scheduler.alphas_cumprod[next_t] if next_t>=0 else self.scheduler.final_alpha_cumprod
        return ddim_v_transition(z,v,a,b)


def optimizer(params):
    # The author has not released AdamW details. These are declared pilot
    # assumptions, not falsely attributed to the paper. Step1 is 1/100 warmup.
    return torch.optim.AdamW(list(params.values()),lr=1e-7,betas=(.9,.999),eps=1e-8,
                             weight_decay=.01,foreach=False)


def base_versions(model):
    return {n:p._version for n,p in model.named_parameters() if '.roles.' not in n}


def gradients(params):
    return {n:None if p.grad is None else p.grad.detach().cpu().clone() for n,p in params.items()}


def local_gradient_check(loss,terms,parameters,capture):
    """Same real graph, independent summed-loss versus component derivatives.

The predeclared relative L2 ceiling is one bf16 epsilon, reflecting the native
bf16 reverse kernels. This is a local derivative check, NOT a comparison of
ten retained full-video graphs; that expensive comparison stays unverified.
"""
    values=list(parameters.values())
    reference=torch.autograd.grad(loss,values,retain_graph=True,allow_unused=True)
    first=torch.autograd.grad(terms['trajectory'],values,retain_graph=True,allow_unused=True)
    second=torch.autograd.grad(.15*terms['retrieval'],values,retain_graph=True,allow_unused=True)
    numerator=denominator=0.
    for p,r,a,b in zip(values,reference,first,second):
        r=torch.zeros_like(p) if r is None else r
        a=torch.zeros_like(p) if a is None else a
        b=torch.zeros_like(p) if b is None else b
        numerator+=float((r.double()-a.double()-b.double()).square().sum())
        denominator+=float(r.double().square().sum())
    relative=(numerator/max(denominator,1e-300))**.5
    ceiling=float(torch.finfo(torch.bfloat16).eps)
    capture.value=None
    result={'status':'PASS' if relative<=ceiling and denominator>0 else 'FAIL',
        'relative_l2':relative,'ceiling':ceiling,'basis':'one native bf16 machine epsilon',
        'total_gradient_l2':denominator**.5,'comparison':'same local graph summed loss vs separate terms',
        'full_ten_graph_comparison':False}
    return result


def state_of(native,opt,progress,protocol_hash,input_hash):
    return {'schema':1,'protocol_sha256':protocol_hash,'input_sha256':input_hash,
            'roles':{role:ad.export_role(native.model,role) for role in ('warm','teacher','student')},
            'optimizer':tree(opt.state_dict()),'pending_gradients':gradients(ad.role_parameters(native.model,'student')),
            'progress':tree(progress),'rng':rng_state()}


def restore(native,opt,state,protocol_hash,input_hash):
    if state['protocol_sha256']!=protocol_hash or state['input_sha256']!=input_hash:raise RuntimeError('Identity changed')
    for role in ('warm','teacher','student'):ad.load_role(native.model,role,state['roles'][role])
    opt.load_state_dict(copy.deepcopy(state['optimizer']))
    for name,p in ad.role_parameters(native.model,'student').items():
        value=state['pending_gradients'][name];p.grad=None if value is None else value.to(p).clone()
    rng_restore(state['rng'])
    observed=state_of(native,opt,state['progress'],protocol_hash,input_hash)
    assert fingerprint(observed)==fingerprint(state),'Full state did not restore exactly'
    return tree(state['progress'])


def begin(native,folder,protocol):
    started=time.monotonic();checks={}
    z=native.initial;t=int(native.scheduler.timesteps[0])
    # Native branch before installing any adapter is the independent baseline.
    with torch.no_grad():
        baseline=native.model(hidden_states=torch.cat((z,native.control),dim=2),encoder_hidden_states=native.prompt,
          timestep=torch.tensor([t],device='cuda'),cross_latents=native.cross,
          image_rotary_emb=native.rotary,return_dict=False)[0]
    spec=ad.install(native.model)
    native.capture=ad.RetrievalCapture(native.model)
    with torch.no_grad():
        zero,response=native.forward(z,t,'warm');repeat,_=native.forward(z,t,'base')
    checks['native_repeat']=compare(baseline,repeat)
    checks['zero_adapter']=compare(baseline,zero)
    assert checks['native_repeat']['pass'] and checks['zero_adapter']['pass'],'Native/zero-adapter changed'
    checks['retrieval_shape']=list(response.shape);del baseline,zero,repeat,response
    # Independent official scheduler compared on all native 50-step endpoints.
    gen=torch.Generator(device='cpu').manual_seed(84)
    x=torch.randn((1,2,3),generator=gen).cuda();v=torch.randn((1,2,3),generator=gen).cuda()
    errors=[]
    for i,tensor in enumerate(native.scheduler.timesteps):
        ti=int(tensor);nt=int(native.scheduler.timesteps[i+1]) if i<49 else -1
        expected=native.scheduler.step(v,ti,x,eta=0,return_dict=False)[0]
        observed=native.transition(x,v,ti,nt)
        result=compare(expected,observed,rtol=2e-6,atol=2e-6)
        assert result['pass'],'DDIM endpoint mismatch'
        errors.append(result['max_abs'])
    checks['native_scheduler_max_abs']=max(errors)
    checks['terminal_alpha']=float(native.scheduler.alphas_cumprod[999])
    params=ad.role_parameters(native.model,'warm');opt=optimizer(params)
    before=ad.export_role(native.model,'warm');versions=base_versions(native.model)
    noise=torch.randn(native.clean.shape,generator=gen).to(native.clean)
    z,target=vp_noise_target(native.clean,noise,native.scheduler.alphas_cumprod[499])
    # Accumulate dense-FM first, then sparse-FM+alignment; one AdamW step.
    # This releases each graph while preserving the paper's shared-adapter math.
    dp,rf=native.forward(z,499,'warm',teacher=True)
    dense=mse(dp,target);dense_detached=dp.detach().clone()
    dense.backward();native.capture.value=None
    dense_value=float(dense.detach());del dp,rf,dense
    sp,rf=native.forward(z,499,'warm')
    sparse=mse(sp,target);alignment=mse(sp,dense_detached)
    (sparse+alignment).backward();native.capture.value=None
    checks['warm_loss']={'sparse':float(sparse.detach()),'dense':dense_value,'alignment':float(alignment.detach())}
    checks['warm_gradient_norm']=norm(params,True)
    assert checks['warm_gradient_norm']>0 and all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
    opt.step();opt.zero_grad(set_to_none=True)
    checks['warm_changed']=any(not torch.equal(before[n],p.detach().cpu()) for n,p in params.items())
    assert checks['warm_changed'];assert versions==base_versions(native.model)
    save(folder/'warm_optimizer.pt',{'optimizer':tree(opt.state_dict()),'completed_updates':1,
                                    'roles':{'warm':ad.export_role(native.model,'warm')}})
    del opt,before,params,sp,rf,sparse,alignment,dense_detached,z,target,noise
    gc.collect();torch.cuda.empty_cache()
    ad.clone_stage2(native.model)
    teacher=ad.role_parameters(native.model,'teacher');student=ad.role_parameters(native.model,'student')
    assert all(torch.equal(student[n],teacher[n]) and student[n].data_ptr()!=teacher[n].data_ptr() for n in student)
    assert not any(p.requires_grad for p in teacher.values())
    checks.update(status='PASS',adapter=spec,seconds=time.monotonic()-started,
                  full_resolution=True,batch=1,formal_paired_training=False,job_id=os.environ['SLURM_JOB_ID'])
    write(folder/'interface.json',checks)
    times=sample_training_grid(native.scheduler.timesteps,10,torch.Generator().manual_seed(439))
    progress={'next_index':0,'times':times,'state':native.initial.cpu().clone(),'records':[],
              'completed_updates':0,'forced_partial_resume_done':False,'cold_restore_count':0,
              'caption_dropout_mask':[False],'sampling_seed':439,'teacher_sha256':fingerprint(ad.export_role(native.model,'teacher'))}
    return optimizer(student),progress


def checkpoint(native,opt,progress,folder,ph,ih,status='CHECKPOINTED'):
    payload=state_of(native,opt,progress,ph,ih)
    artifact=save(folder/f'state_{progress["next_index"]:02d}_{os.environ["SLURM_JOB_ID"]}_{time.time_ns()}.pt',payload)
    receipt={'status':status,'complete_state':True,'protocol_sha256':ph,'state_fingerprint':fingerprint(payload),
             'progress':{'next_index':progress['next_index'],'completed_updates':progress['completed_updates']},
             'artifacts':[artifact], 'utc':utc()}
    write(folder/('checkpoint_receipt.json' if status=='CHECKPOINTED' else 'final_state.json'),receipt)
    return receipt


def run(scene,mode):
    started=time.monotonic();folder=RUN/'pilot'/scene;folder.mkdir(parents=True,exist_ok=True)
    protocol=read(RUN/'protocol.json');ph=digest(RUN/'protocol.json');ih=fingerprint(protocol['fixtures'][scene])
    torch.set_num_threads(4);torch.manual_seed(2026);random.seed(2026);np.random.seed(2026)
    torch.cuda.reset_peak_memory_stats();native=Native(scene)
    load_seconds=time.monotonic()-started
    print(json.dumps({'event':'real_model_loaded','scene':scene,'seconds':load_seconds}),flush=True)
    resume=folder/('final_state.json' if mode=='cold' else 'checkpoint_receipt.json')
    if resume.exists():
        receipt=read(resume);state=torch.load(checked(receipt['artifacts'][0]),map_location='cpu',weights_only=False)
        assert fingerprint(state)==receipt['state_fingerprint']
        ad.install(native.model);ad.clone_stage2(native.model);native.capture=ad.RetrievalCapture(native.model)
        opt=optimizer(ad.role_parameters(native.model,'student'))
        progress=restore(native,opt,state,ph,ih);del state
        append(folder/'restore_checks.jsonl',{'status':'PASS','job_id':os.environ['SLURM_JOB_ID'],
          'source_sha256':receipt['artifacts'][0]['sha256'],'exact_state':True,'next_index':progress['next_index'],'utc':utc()})
        progress['cold_restore_count']+=1
    else:
        if mode=='cold':raise RuntimeError('No final checkpoint')
        opt,progress=begin(native,folder,protocol)
    if mode=='cold':
        with torch.no_grad():pred,_=native.forward(native.initial,499,'student')
        expected=torch.load(folder/'final_prediction.pt',map_location='cpu',weights_only=True)
        diff=compare(pred.cpu(),expected,rtol=0,atol=0)
        assert diff['pass'],'Cold reload prediction changed despite exact states'
        write(folder/'cold_complete.json',{'status':'PASS','exact_state':True,'prediction':diff,
            'seconds':time.monotonic()-started,'peak_memory_bytes':torch.cuda.max_memory_allocated(),
            'job_id':os.environ['SLURM_JOB_ID'],'formal_quality_verified':False})
        return 0
    student=ad.role_parameters(native.model,'student');teacher=ad.role_parameters(native.model,'teacher')
    versions=base_versions(native.model);initial_student=ad.export_role(native.model,'student')
    times=progress['times'];soft=float(os.environ.get('TEACHGS_SOFT_SECONDS','1200'))
    for i in range(progress['next_index'],len(times)):
        began=time.monotonic();z=progress['state'].cuda();t=times[i]
        assert not z.requires_grad
        with torch.no_grad():target=native.forward(z,t,'teacher',teacher=True)
        prediction=native.forward(z,t,'student')
        loss,terms=local_distillation(prediction,target)
        if i==0:
            gradient_check=local_gradient_check(loss,terms,student,native.capture)
            write(folder/'native_gradient_check.json',gradient_check)
            assert gradient_check['status']=='PASS','Real native loss-gradient algebra mismatch'
        with torch.no_grad():next_z=native.transition(z,prediction[0].detach(),t,times[i+1] if i<9 else -1).cpu()
        (loss/len(times)).backward();native.capture.value=None
        record={'index':i,'timestep':t,'next_timestep':times[i+1] if i<9 else -1,
                'loss':float(loss.detach()),'trajectory':float(terms['trajectory'].detach()),
                'retrieval':float(terms['retrieval'].detach()),'seconds':time.monotonic()-began,
                'job_id':os.environ['SLURM_JOB_ID']}
        assert np.isfinite(record['loss'])
        progress['records'].append(record);progress['state']=next_z;progress['next_index']=i+1
        append(folder/'steps.jsonl',record);print(json.dumps(record),flush=True)
        del target,prediction,loss,terms,z;gc.collect()
        force=i==2 and not progress['forced_partial_resume_done']
        if i<9 and (force or STOP or time.monotonic()-started>soft):
            progress['forced_partial_resume_done']|=force
            checkpoint(native,opt,progress,folder,ph,ih)
            return 75
    grad_norm=norm(student,True)
    assert grad_norm>0 and all(p.grad is not None and torch.isfinite(p.grad).all() for p in student.values())
    assert all(p.grad is None for p in teacher.values())
    assert fingerprint(ad.export_role(native.model,'teacher'))==progress['teacher_sha256']
    assert versions==base_versions(native.model)
    opt.step();opt.zero_grad(set_to_none=True);progress['completed_updates']=1
    changed=any(not torch.equal(initial_student[n],p.detach().cpu()) for n,p in student.items());assert changed
    with torch.no_grad():final_prediction,_=native.forward(native.initial,499,'student')
    save(folder/'final_prediction.pt',final_prediction.cpu());del final_prediction
    receipt=checkpoint(native,opt,progress,folder,ph,ih,'FINAL_STATE')
    write(folder/'complete.json',{'status':'PASS','scene':scene,'full_resolution':True,'batch':1,
        'actual_stage1_updates':1,'actual_stage2_updates':1,'rollout_queries':len(times),
        'cold_restore_count':progress['cold_restore_count'],'stage2_gradient_norm':grad_norm,
        'student_changed':changed,'teacher_unchanged':True,'base_unchanged':True,
        'query_seconds':sum(r['seconds'] for r in progress['records']),
        'last_segment_seconds':time.monotonic()-started,'load_seconds_last_segment':load_seconds,
        'peak_memory_bytes':torch.cuda.max_memory_allocated(),'final_checkpoint':receipt['artifacts'][0],
        'formal_quality_verified':False,'fixture_kind':'sparse_cache_with_declared_synthetic_control_perturbation',
        'limitations':['No privileged dense training pair','No 500/2000-update training',
          'Microbatch1 only; paper batch2 capacity unverified','Native GSFixer VP velocity convention assumed'],
        'job_id':os.environ['SLURM_JOB_ID']})
    return 0


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scene',required=True)
    parser.add_argument('--mode',choices=('pilot','cold'),default='pilot');args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Real-model gate requires an allocated HPC job')
    if hasattr(signal,'SIGUSR1'):
        def stop(signum,frame):
            global STOP
            STOP=True
        signal.signal(signal.SIGUSR1,stop)
    try:return run(args.scene,args.mode)
    except BaseException as error:
        folder=RUN/'pilot'/args.scene
        write(folder/f'failure_{args.mode}_{os.environ["SLURM_JOB_ID"]}.json',
              {'status':'FAILED','error':repr(error),'traceback':traceback.format_exc(),'utc':utc(),
               'peak_memory_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None})
        raise


if __name__=='__main__':raise SystemExit(main())
