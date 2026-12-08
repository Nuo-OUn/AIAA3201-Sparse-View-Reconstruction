"""24 matched NEW full repairs; original diffusion weights plus selected960 LoRA."""
import argparse
import gc
import time
import numpy as np
import torch
from .common import *
from scripts.gsfixer_multimode_20261023.data_gpu import real_rgb
from scripts.tracegs_reproduction_20261021 import adapters as ad
from scripts.gsfixer_joint_denoising_20261021.synchronization import step_with_clean_correction

def run(task):
    allocated();row=next(r for r in read(RUN/'planning/inference.json') if r['task']==task)
    seg=Segment(RUN/'generation'/task);model=sampler(seg.folder)
    ptr=read(folder(row['pair'],row['mode'])/'complete.json')['condition']
    c=torch.load(checked(ptr),map_location='cpu',weights_only=False)
    identity=dict(task=row,condition=ptr,adapter=None)
    if row['model']!='G0':
        record=read(RUN/'training'/row['model']/f'endpoint_{updates():03d}.json')['adapter']
        saved=torch.load(checked(record),map_location='cpu',weights_only=False)
        assert saved['completed_updates']==updates() and saved['group']==row['model']
        assert saved['protocol_sha256']==digest(RUN/'protocol.json')
        model.prepare_manual();ad.install(model.pipe.transformer,seed=GROUPS[row['model']][1])
        ad.load_role(model.pipe.transformer,'warm',saved['adapter_state'])
        ad.activate(model.pipe.transformer,'warm');model.pipe.transformer.requires_grad_(False)
        identity['adapter']=record
    scheduler=model.scheduler(c)
    if seg.resumed:assert seg.state['identity']==identity
    else:
        generator=torch.Generator(device='cuda').manual_seed(row['seed'])
        with torch.no_grad():
            latent=model.pipe.prepare_latents(1,16,49,480,720,torch.bfloat16,torch.device('cuda'),generator)
        seg.state=dict(identity=identity,next_step=0,latent=latent.cpu(),seconds=[],noise_rng=generator.get_state().cpu())
    seg.restore_rng_after_loading();state=seg.state
    while state['next_step']<50:
        if not seg.enough(40):seg.save({'next_step':state['next_step'],'task':task},'Full DDIM continuation');return 75
        i=state['next_step'];started=time.monotonic()
        with torch.no_grad():
            v=model.predict(state['latent'],c,scheduler,i)
            z=step_with_clean_correction(scheduler,state['latent'].cuda(),v,scheduler.timesteps[i])
        assert torch.isfinite(z).all();state['latent']=z.to(torch.bfloat16).cpu()
        state['next_step']+=1;state['seconds'].append(time.monotonic()-started)
        if state['next_step']%10==0:seg.save({'next_step':state['next_step'],'task':task},'Sampler state/RNG')
    if not seg.enough(140):seg.save({'next_step':50,'task':task},'Reserve decode/evaluation');return 75
    rgb=model.final_rgb(state['latent']);assert rgb.shape==(49,480,720,3) and torch.isfinite(rgb).all()
    cache=save_torch(seg.folder/'rgb.pt',dict(rgb_uint8=(rgb*255).round().to(torch.uint8),camera_ids=c['camera_ids'],identity=identity))
    rgb=(rgb*255).round().to(torch.uint8).float()/255.
    # Scores use this uniform uint8 representation for every new arm.
    del model;gc.collect();torch.cuda.empty_cache()
    from .metrics import Metric
    metric=Metric();plan=read(RUN/'planning/pairs'/f'{row["pair"]}.json');frames=plan['modes'][row['mode']]
    assert [f['camera_id'] for f in frames]==c['camera_ids']
    rows=[]
    for i,f in enumerate(frames):
        if i in (0,48):continue
        prediction=rgb[i].permute(2,0,1)
        rows.append(dict(index=i,camera_id=f['camera_id'],**metric(prediction,real_rgb(f))))
    write(seg.folder/'metrics.json',dict(task=row,rows=rows,gt_source='real photograph',reference_frames_scored=False))
    from PIL import Image
    for i in (9,23,38):Image.fromarray((rgb[i].numpy()*255).round().astype(np.uint8)).save(seg.folder/f'frame_{i:02d}.png')
    from torchvision.io import write_video
    write_video(str(seg.folder/'video.mp4'),(rgb*255).round().to(torch.uint8),fps=8,video_codec='libx264',options={'crf':'12'})
    seg.finish(dict(identity=identity,cache=cache,metrics=pointer(seg.folder/'metrics.json'),video=pointer(seg.folder/'video.mp4'),
                    generation_seconds=sum(state['seconds']),steps=50,seed=row['seed'],test_access=False))
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args();raise SystemExit(run(a.task))
