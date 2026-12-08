"""One native 3DGS update per step; generated videos are immutable RGB inputs.

Each child process owns one Gaussian model. No diffusion/LoRA/VGGT is loaded.
Four independent lanes provide parallelism without changing the optimizer.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from .common import *

def checkpoint_receipt(lane, state, child=None):
    path=RUN/'lanes'/str(lane)/'state.json';write(path,state)
    artifacts=[dict(path=str(path.relative_to(RUN)),sha256=digest(path),bytes=path.stat().st_size,role='full_state')]
    if child:
        p=checked(child);artifacts.append(dict(path=str(p.resolve().relative_to(RUN.resolve())),sha256=digest(p),bytes=p.stat().st_size,role='full_state'))
    write(RUN/'lanes'/str(lane)/'checkpoint_receipt.json',dict(status='CHECKPOINTED',complete_state=True,
        protocol_sha256=digest(RUN/'protocol.json'),progress=state,artifacts=artifacts))

def lane(index):
    started=time.monotonic();soft=float(os.environ['TEACHGS_SOFT_SECONDS'])
    tasks=read(RUN/'planning/assignment.json')[str(index)];folder=RUN/'lanes'/str(index)
    stop=[False];signal.signal(signal.SIGUSR1,lambda *args:stop.__setitem__(0,True))
    done=[]
    for number,task in enumerate(tasks):
        output=RUN/'cases'/task;ready=output/'complete.json'
        if ready.exists():
            rec=read(ready);assert rec['status']=='PASS' and rec['updates']==2000
            for ptr in rec['artifacts']:checked(ptr)
            done.append(task);continue
        if stop[0] or time.monotonic()-started>soft-120:
            checkpoint_receipt(index,dict(done=done,next=task));return 75
        while True:
            remaining=soft-(time.monotonic()-started)
            env=dict(os.environ,TEACHGS_SOFT_SECONDS=str(max(1,remaining)))
            cmd=[sys.executable,'-B','-m',__package__+'.worker','--mode','case','--task',task]
            if number==0 and not (output/'latest.json').exists():cmd+=['--probe']
            write(folder/'progress.json',dict(task=task,done=done,job=os.environ['SLURM_JOB_ID'],utc=utc()))
            log=RUN/'logs'/f"{task}_{os.environ['SLURM_JOB_ID']}"
            with log.with_suffix('.out').open('a') as out,log.with_suffix('.err').open('a') as err:
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=err)
                old=signal.signal(signal.SIGUSR1,lambda *args:child.send_signal(signal.SIGUSR1))
                code=child.wait();signal.signal(signal.SIGUSR1,old)
            if code==76:
                assert read(output/'probe_saved.json')['updates']==8
                checked(read(output/'latest.json'));continue  # Cold process restart inside same allocation.
            if code==75:
                checkpoint_receipt(index,dict(done=done,next=task),read(output/'latest.json'));return 75
            if code:
                write(folder/'failure.json',dict(task=task,code=code,log=str(log),utc=utc()))
                raise RuntimeError(f'{task}: preserve failure, no blind retry')
            assert read(ready)['status']=='PASS';done.append(task);break
    write(folder/'complete.json',dict(status='PASS',tasks=done,count=len(done),utc=utc()))
    return 0

def run_case(task,probe=False):
    import random
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from p4.train import load_backend,_restore_gaussian_parameters,default_pipeline,build_render_camera,capture_rng,restore_rng,_atomic_torch_save
    from p4.evaluate import aggregate_metrics
    assert os.environ.get('SLURM_JOB_ID') and 'A800' in torch.cuda.get_device_name(0)
    started=time.monotonic();soft=float(os.environ['TEACHGS_SOFT_SECONDS']);stop=[False]
    for sig in (signal.SIGUSR1,signal.SIGTERM):signal.signal(sig,lambda *args:stop.__setitem__(0,True))
    torch.set_num_threads(4)
    protocol=read(RUN/'protocol.json');ph=digest(RUN/'protocol.json')
    cfg=read(RUN/'planning/cases.json')[task];scene=read(RUN/'planning/scenes.json')[cfg['scene']]
    output=RUN/'cases'/task;output.mkdir(parents=True,exist_ok=True)
    random.seed(20261023);np.random.seed(20261023);torch.manual_seed(20261023);torch.cuda.manual_seed_all(20261023)
    backend=load_backend();options=SimpleNamespace(**scene['parent_protocol']['optimizer'])
    assert backend.commit==scene['parent_protocol']['vendor_commit']
    parent=torch.load(checked(scene['parent']),map_location='cpu',weights_only=False)
    assert parent['iteration']==7000 and parent['camera_order']==[c['image_name'] for c in scene['train']]
    restored=(output/'latest.json').exists()
    state=torch.load(checked(read(output/'latest.json')),map_location='cpu',weights_only=False) if restored else None
    if state:assert state['protocol_sha256']==ph and state['task']==task
    captured=state['gaussians'] if state else parent['gaussians']
    def model_from_capture(cap):
        g=backend.GaussianModel(3,options.optimizer_type)
        # The parent disabled exposure and never serialized exposure parameters.
        # The identity exposure below is frozen and is never used by the renderer.
        g._exposure=torch.nn.Parameter(torch.eye(3,4,device='cuda')[None].repeat(len(scene['train']),1,1),requires_grad=False)
        g.pretrained_exposures=None
        g.restore(_restore_gaussian_parameters(torch,cap),options)
        assert equal_state(cap,g.capture()), 'Native Gaussian/Adam restore changed the state'
        for param in g.optimizer.param_groups:
            assert param['params'][0].is_leaf and param['params'][0].requires_grad
        return g
    g=model_from_capture(captured);pipe=default_pipeline();background=torch.zeros(3,device='cuda')
    initial_steps=scene['parent_adam_steps'];assert len(initial_steps)==1
    updates=state['updates'] if state else 0
    timing=state['timing'] if state else dict(training_seconds=0.,evaluation_seconds=0.,generated_updates=0)
    real_cameras=[build_render_camera(c['w2c'],c['K'],c['width'],c['height'],torch) for c in scene['train']]
    def rgb(ptr):
        p=checked(ptr)
        with Image.open(p) as im:arr=np.asarray(im.convert('RGB')).copy()
        return torch.from_numpy(arr).permute(2,0,1).float().cuda()/255.
    real_images=[rgb(c['rgb']) for c in scene['train']]
    generated=None;generated_cameras=[]
    if cfg['model']!='REAL_ONLY':
        cache=torch.load(checked(cfg['cache']),map_location='cpu',weights_only=False)
        assert cache['camera_ids']==[f['camera_id'] for f in cfg['frames']]
        generated=cache['rgb_uint8']
        for f in cfg['frames']:
            c=f['camera'];generated_cameras.append(build_render_camera(c['w2c'],c['K'],c['width'],c['height'],torch))
    def render(camera):return backend.render(camera,g,pipe,background,use_trained_exp=False)['render']
    # Independent initial PLY export versus full optimizer checkpoint, on one actual camera.
    if not restored:
        with torch.no_grad():reference=render(real_cameras[0]).clone()
        ply=backend.GaussianModel(3);ply.load_ply(str(checked(scene['ply'])),use_train_test_exp=False)
        ply.active_sh_degree=g.active_sh_degree
        with torch.no_grad():other=backend.render(real_cameras[0],ply,pipe,background,use_trained_exp=False)['render']
        assert torch.allclose(reference,other,atol=protocol['render_restore_atol'],rtol=protocol['render_restore_rtol'])
        write(output/'initialization.json',dict(status='PASS',parent=scene['parent'],
            exact_gaussian_adam=True,ply_render_max_abs=float((reference-other).abs().max()),
            exposure='disabled in parent and experiment',sampling_hash=object_hash(scene['sampling']),gpu=torch.cuda.get_device_name(0)))
        del ply,other,reference
    # Restore RNG only after constructors, image I/O and metric model initialization.
    alex=Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth';assert alex.exists(), 'No implicit download allowed'
    import lpips
    perceptual=lpips.LPIPS(net='alex',version='0.1',eval_mode=True,verbose=False).cuda().eval()
    for p in perceptual.parameters():p.requires_grad_(False)
    restore_rng(torch,state['rng'] if state else parent['rng'])
    if restored:
        assert equal_state(state['rng'],capture_rng(torch))
        with torch.no_grad():p=render(real_cameras[0]).cpu()
        assert torch.allclose(p,state['restore_render'],atol=protocol['render_restore_atol'],rtol=protocol['render_restore_rtol'])
        write(output/'restores'/f"u{updates:04d}_job{os.environ['SLURM_JOB_ID']}.json",dict(status='PASS',updates=updates,
            full_state_exact=True,rng_exact=True,render_max_abs=float((p-state['restore_render']).abs().max()),utc=utc()))
        if (output/'probe_saved.json').exists() and updates==8:
            write(output/'cold_restore_pass.json',dict(status='PASS',updates=8,process_id=os.getpid(),utc=utc()))
    del captured,parent,state
    def save(reason):
        torch.cuda.synchronize()
        with torch.no_grad():restore_render=render(real_cameras[0]).detach().cpu()
        cp=dict(protocol_sha256=ph,task=task,updates=updates,global_iteration=7000+updates,
            gaussians=g.capture(),rng=capture_rng(torch),timing=timing,reason=reason,restore_render=restore_render,
            parent=scene['parent'],sampling_hash=object_hash(scene['sampling']))
        p=output/('checkpoint_1000.pt' if updates==1000 else 'checkpoint_latest.pt')
        _atomic_torch_save(torch,cp,p);write(output/'latest.json',pointer(p))
    def evaluate(count):
        target=output/'evaluation'/f'{count:04d}.json'
        if target.exists():
            prior=read(target);assert prior['protocol_sha256']==ph and prior['updates']==count;return
        start=time.monotonic();rows=[];validation=scene['validation']['targets']
        fixed={validation[k]['image_name'] for k in (0,len(validation)//2,len(validation)-1)}
        with torch.no_grad():
            for split,items in [('train_registered',scene['train']),('validation',validation)]:
                for item in items:
                    if split=='validation':camera=build_render_camera(item['model_w2c'],item['K_colmap'],item['width'],item['height'],torch)
                    else:camera=build_render_camera(item['w2c'],item['K'],item['width'],item['height'],torch)
                    pred=render(camera).clamp(0,1);gt=rgb(item['rgb']);assert pred.shape==gt.shape and torch.isfinite(pred).all()
                    mse=float((pred-gt).square().mean());assert mse>0
                    row=dict(split=split,image_name=item['image_name'],mse=mse,psnr_db=float(-10*np.log10(mse)),
                        ssim=float(backend.losses.ssim(pred[None],gt[None])),lpips_alex=float(perceptual(pred[None]*2-1,gt[None]*2-1)))
                    assert all(np.isfinite(row[k]) for k in ('mse','psnr_db','ssim','lpips_alex'));rows.append(row)
                    if split=='validation' and item['image_name'] in fixed:
                        folder=output/'images'/f'{count:04d}';folder.mkdir(parents=True,exist_ok=True)
                        pixels=np.rint(pred.permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                        Image.fromarray(pixels).save(folder/item['image_name'])
        aggregates={s:aggregate_metrics([x for x in rows if x['split']==s],[x['image_name'] for x in rows if x['split']==s]) for s in ('train_registered','validation')}
        write(target,dict(status='PASS',protocol_sha256=ph,task=task,updates=count,rows=rows,aggregate=aggregates,
            camera_source=scene['validation']['target_camera_source'],no_test_access=True))
        timing['evaluation_seconds']+=time.monotonic()-start
    if updates==0:evaluate(0)
    if updates in (1000,2000):evaluate(updates)
    trace=output/'loss.jsonl'
    for u in range(updates+1,2001):
        tick=time.monotonic();step=7000+u;g.update_learning_rate(step)
        if step%1000==0:g.oneupSHdegree()
        ri=scene['sampling']['real'][u-1]
        pred=render(real_cameras[ri]);target=real_images[ri]
        real=(1-options.lambda_dssim)*backend.losses.l1_loss(pred,target)+options.lambda_dssim*(1-backend.losses.ssim(pred,target))
        assert torch.isfinite(real);real.backward();gen_value=None
        gi=scene['sampling']['generated'][u-1]
        if generated is not None and gi is not None:
            index=cfg['indices'][gi]
            gp=render(generated_cameras[index]);gp=F.interpolate(gp[None],size=(480,720),mode='bilinear',align_corners=False)[0]
            gt=generated[index].permute(2,0,1).float().cuda()/255.
            gl=(1-options.lambda_dssim)*backend.losses.l1_loss(gp,gt)+options.lambda_dssim*(1-backend.losses.ssim(gp,gt))
            assert torch.isfinite(gl);(protocol['generated_weight']*gl).backward();gen_value=float(gl.detach())
            timing['generated_updates']+=1
            del gp,gt,gl
        if u<=8 or u%50==0:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for pg in g.optimizer.param_groups for p in pg['params'])
        g.optimizer.step();g.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize();timing['training_seconds']+=time.monotonic()-tick;updates=u
        assert len(g.get_xyz)==scene['parent_points']
        with trace.open('a') as stream:
            stream.write(json.dumps(dict(update=u,global_step=step,real_loss=float(real.detach()),generated_loss=gen_value,
                real_index=ri,generated_index=gi if generated is not None else None,lr_xyz=g.optimizer.param_groups[0]['lr'],
                seconds=time.monotonic()-tick,job_id=os.environ['SLURM_JOB_ID']))+'\n')
        if u%50==0 or u<=8:print(json.dumps(dict(task=task,update=u,real_loss=float(real.detach()),generated_loss=gen_value,seconds=timing['training_seconds'])),flush=True)
        del real,pred
        if probe and u==8:
            save('planned_cold_process_probe');write(output/'probe_saved.json',dict(status='PASS',updates=8,pid=os.getpid()));return 76
        if u%250==0 or stop[0] or time.monotonic()-started>=soft-60:save('periodic_or_safe_boundary')
        if u in (1000,2000):evaluate(u)
        if updates<2000 and (stop[0] or time.monotonic()-started>=soft-60):return 75
    assert updates==2000
    actual_steps=sorted({float(v['step']) for v in g.optimizer.state.values()})
    assert actual_steps==[initial_steps[0]+2000]
    assert timing['generated_updates']==(0 if generated is None else 500)
    artifacts=[read(output/'latest.json')]+[pointer(output/'evaluation'/f'{u:04d}.json') for u in (0,1000,2000)]+[pointer(trace)]
    write(output/'complete.json',dict(status='PASS',task=task,updates=updates,global_iteration=9000,
        actual_optimizer_steps=actual_steps,parent_optimizer_steps=initial_steps,points=scene['parent_points'],
        timing=timing,artifacts=artifacts,gpu=torch.cuda.get_device_name(0),peak_bytes=torch.cuda.max_memory_allocated(),
        protocol_sha256=ph,source=cfg,utc=utc()))
    return 0

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['lane','case'],required=True)
    parser.add_argument('--lane',type=int);parser.add_argument('--task');parser.add_argument('--probe',action='store_true');a=parser.parse_args()
    try:return lane(a.lane) if a.mode=='lane' else run_case(a.task,a.probe)
    except BaseException as e:
        if not isinstance(e,SystemExit):
            write(RUN/'failures'/f"{a.task or 'lane'+str(a.lane)}_{os.environ.get('SLURM_JOB_ID')}_{os.getpid()}.json",dict(error=repr(e),utc=utc()))
        raise

if __name__=='__main__':raise SystemExit(main())
