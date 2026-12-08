"""Render exact real cameras, then cache frozen conditioning and real GT latents."""
import argparse
import gc
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .common import *

def real_rgb(frame):
    im=Image.open(checked(frame['rgb'])).convert('RGB')
    x=torch.from_numpy(np.array(im).copy()).permute(2,0,1).float()/255.
    return F.interpolate(x[None],(480,720),mode='bilinear',align_corners=False)[0]

def render_scene(scene):
    allocated();torch.set_num_threads(4)
    assets=read(RUN/'planning/assets.json');info=dict(assets['scenes'][scene])
    from .parent import configure
    configure()
    receipt=read(RUN/'parents'/scene/'complete.json');assert receipt['status']=='PASS'
    info.update(parent=receipt['parent'],sparse_ply=receipt['sparse_ply'])
    seg=Segment(RUN/'render_progress'/scene)
    if info['backend']=='native':
        native_imports()
        from datasets.gaussian_model import GaussianModel
        from gaussian_renderer import render
        from utils.camera_utils import SampleCamera,CameraInfo
        from scripts.gsfixer_joint_denoising_20261021 import common as old
        old.native_imports=native_imports
        args=old.native_args(scene,seg.folder)
        from scripts.gsfixer_abc_search_20261019.fast_v2.ownership import owned_restore
        state=torch.load(checked(info['parent']),map_location='cpu',weights_only=False)['gaussians']
        g=GaussianModel(state['extra']['max_sh_degree'],state['extra']['optimizer_type'])
        owned_restore(g,state,args.opt,'cuda')
        def predict(c):
            cam=CameraInfo(None,None,np.asarray(c['K']),np.asarray(c['w2c']),None,None,c['width'],c['height'])
            return render(SampleCamera(cam),g,args.pipe,torch.zeros(3,device='cuda'),use_trained_exp=False,separate_sh=False)['render']
    else:
        from p4.train import load_backend,render_view
        backend=load_backend();g=backend.GaussianModel(3)
        g.load_ply(str(checked(info['sparse_ply'])),use_train_test_exp=False)
        def predict(c):return render_view(backend,g,np.asarray(c['w2c']),np.asarray(c['K']),c['width'],c['height'])
    for pair in info['pairs']:
        plan=read(RUN/'planning/pairs'/f'{pair}.json')
        for mode,frames in plan['modes'].items():
            out=folder(pair,mode);done=out/'render.json'
            if done.exists():checked(read(done)['control']);continue
            if not seg.enough(70):
                seg.state={'scene':scene,'pair':pair,'mode':mode};seg.save(seg.state,'Finished renders retained');return 75
            images=[]
            with torch.no_grad():
                for i,f in enumerate(frames):
                    if i in (0,48):rgb=real_rgb(f)
                    else:
                        value=predict(f['camera'])
                        rgb=F.interpolate(value[None],(480,720),mode='bilinear',align_corners=False)[0].cpu()
                    images.append(rgb)
            control=torch.stack(images);assert control.shape==(49,3,480,720) and torch.isfinite(control).all()
            ptr=save_torch(out/'control.pt',dict(control_rgb=control,camera_ids=[f['camera_id'] for f in frames],
                           parent=info['parent'],pair=pair,mode=mode,reference_ids=[frames[0]['camera_id'],frames[-1]['camera_id']]))
            write(done,dict(status='PASS',control=ptr,pair_plan=pointer(RUN/'planning/pairs'/f'{pair}.json'),
                model_updated=False,gt_input_indices=[0,48],interior_gt_used_as_input=False))
    seg.finish({'scene':scene});return 0

def conditions(scene):
    allocated();seg=Segment(RUN/'preparation'/scene)
    model=sampler(seg.folder,features=True)
    assets=read(RUN/'planning/assets.json')
    for pair in assets['scenes'][scene]['pairs']:
        plan=read(RUN/'planning/pairs'/f'{pair}.json')
        caption_file=RUN/'data'/pair/'caption.json'
        if caption_file.exists():caption=read(caption_file)['text']
        else:
            pack=torch.load(checked(read(folder(pair,'normal')/'render.json')['control']),map_location='cpu',weights_only=False)
            with torch.no_grad():caption=model.fixer.get_caption(model.opts,pack['control_rgb'][0].cuda())
            write(caption_file,dict(text=caption,source='normal first reference, fixed across modes'))
            del pack
        original_caption=model.fixer.get_caption
        model.fixer.get_caption=lambda opts,image:caption
        try:
            for mode,frames in plan['modes'].items():
                out=folder(pair,mode);complete=out/'complete.json'
                if complete.exists():
                    rec=read(complete);checked(rec['condition'])
                    if rec.get('clean'):checked(rec['clean'])
                    continue
                if not seg.enough(130):
                    seg.state={'pair':pair,'mode':mode};seg.save(seg.state,'Cached modes retained');return 75
                pack=torch.load(checked(read(out/'render.json')['control']),map_location='cpu',weights_only=False)
                captured={}
                class Ready(Exception):pass
                def hook(module,args,kwargs):
                    captured.update(cpu_tree(kwargs));captured.update(scheduler_config=dict(model.pipe.scheduler.config),
                        scheduler_timesteps=model.pipe.scheduler.timesteps.cpu().clone(),camera_ids=pack['camera_ids'],
                        pair=pair,mode=mode,reference_ids=pack['reference_ids'],caption=caption,
                        transformer_training=module.training,tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_tf32=torch.backends.cudnn.allow_tf32,cudnn_benchmark=False)
                    raise Ready()
                handle=model.pipe.transformer.register_forward_pre_hook(hook,with_kwargs=True)
                try:
                    with torch.no_grad():model.fixer.repair(pack['control_rgb'].cuda())
                except Ready:pass
                finally:handle.remove();model.pipe.maybe_free_model_hooks()
                assert captured['hidden_states'].shape==(2,13,32,60,90)
                # Text dropout means an actual empty T5 prompt, not a zero tensor.
                with torch.no_grad():
                    empty=model.pipe.encode_prompt(prompt='',negative_prompt='',do_classifier_free_guidance=False,
                       num_videos_per_prompt=1,device=torch.device('cuda'))[0]
                captured['empty_prompt']=empty.cpu();model.pipe.maybe_free_model_hooks()
                cp=save_torch(out/'condition.pt',captured);target=None
                if plan['role']=='train':
                    gt=torch.stack([real_rgb(f) for f in frames])
                    video=(gt.permute(1,0,2,3)[None]*2-1).to('cuda',dtype=torch.bfloat16)
                    with torch.no_grad():
                        z=model.pipe.vae.encode(video)[0].mode()*model.pipe.vae.config.scaling_factor
                    z=z.permute(0,2,1,3,4).contiguous().cpu()
                    assert z.shape==(1,13,16,60,90) and torch.isfinite(z).all()
                    target=save_torch(out/'real_target.pt',dict(clean=z,camera_ids=pack['camera_ids'],
                        rgb_sources=[f['rgb'] for f in frames],kind='VAE posterior mode of real RGB; not teacher'))
                    del gt,video,z;model.pipe.maybe_free_model_hooks()
                write(complete,dict(status='PASS',condition=cp,clean=target,reference_ids=pack['reference_ids'],
                      caption=pointer(caption_file),role=plan['role'],test_access=False))
                del captured,pack,empty;gc.collect();torch.cuda.empty_cache()
        finally:model.fixer.get_caption=original_caption
    seg.finish(dict(scene=scene,modes=len(assets['scenes'][scene]['pairs'])*3,real_gt=True));return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene');p.add_argument('--mode',choices=['render','conditions']);a=p.parse_args()
    raise SystemExit(render_scene(a.scene) if a.mode=='render' else conditions(a.scene))
