"""Pixel credit through one fixed, preconditioned Gaussian SGD update.

For Lp=.5*mean((R(phi)-Y)^2), phi'=phi-P*(gO+lambda*gP),
the exact smooth-region derivative is lambda/N * J(phi) P^T gQ(phi').
The native rasterizer has first-order autograd only, so Jv uses symmetric
parameter perturbations. Its validity is checked independently by perturbing
Y and rebuilding the complete one-step student, not by reusing this formula.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from .feedback import RUN
from scripts.gsfixer_abc_search_20261019.fast_v2.common import ROOT,SOURCE,PARAMS,read,write,digest,checked,utc

CONTRACT={
    'schema':'teachgs-pixel-credit-v1','parent_global_iteration':7000,
    'probe_lambda':1.0,'preconditioner_lr_scale':.1,
    'preconditioner_rms_damping':.1,'preconditioner_epsilon':1e-8,
    'preconditioner':'0.1*native_LR7001/(sqrt(parent_Adam_exp_avg_sq/(1-beta2^step))+0.1*group_RMS+1e-8)',
    'preconditioner_depends_on_Y_or_Q':False,'differentiate_Adam':False,
    'P_loss':'.5 mean RGB squared error over selected generated frames and pixels',
    'O_loss':'native (1-dssim)*L1+dssim*(1-SSIM), equal mean over original registered inputs',
    'Q_loss':'.5 mean RGB squared error, equal mean over twelve teacher views',
    'default_frame_indices':[12,24,36],'parameter_groups':['A','G','O'],
    'group_weights':[1.,1.,1.],'fixed_topology_cameras_exposure':True,
    'jvp_relative_parameter_rms':1e-4,'jvp_stability_relative_l2':.2,'jvp_stability_cosine':.95,
    'Y_fd_epsilons':[.005,.01,.02],'Y_fd_relative_tolerance':.2,
    'Y_fd_noise_multiplier':8.,'Y_fd_required_passes':2,
    'descent_max_pixel_change':.01,'descent_noise_multiplier':3.,
    'numerical_baseline_repeats':3,'parent_parameter_denominator_floor':1e-3,
    'Q_precision':'render float32, squared-error reduction float64',
    'credit':'raw analytic pixel derivative; any generator-loss normalization is external and must be disclosed',
    'final_reconstruction':'unchanged native optimizer/schedule; this SGD layer is training-only surrogate',
}
CONTRACT_SHA=hashlib.sha256(json.dumps(CONTRACT,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def native_imports():
    """Do not call the frozen inference-only helper in a generator process."""
    if str(SOURCE) not in sys.path:sys.path.insert(0,str(SOURCE))
    import utils.loss_utils
    import gaussian_renderer
    from datasets.gaussian_model import GaussianModel
    from utils.camera_utils import Camera,SampleCamera,CameraInfo
    return GaussianModel,Camera,SampleCamera,CameraInfo,gaussian_renderer.render


def normalize_video(value):
    import torch
    if isinstance(value,dict):
        if 'rgb' in value:value=value['rgb']
        elif 'video' in value:value=value['video']
        elif 'data' in value:value=torch.stack([x['image'] for x in value['data']])
        else:raise ValueError('Video requires rgb/video/data')
    value=torch.as_tensor(value).float()
    if tuple(value.shape)==(49,480,720,3):value=value.permute(0,3,1,2)
    assert tuple(value.shape)==(49,3,480,720) and torch.isfinite(value).all()
    return value.contiguous()


class PixelFeedback:
    """Lightweight native Gaussian model; no video model is imported here."""
    def __init__(self,episode):
        import numpy as np
        import torch
        from torch.utils.data._utils.collate import default_collate
        from scripts.gsfixer_reproduction_20261012.adapter.project_input import ProjectParser,ProjectDataset
        from scripts.gsfixer_reproduction_20261012.runtime.runner import fingerprint_source
        from scripts.gsfixer_abc_search_20261019.fast_v2.ownership import owned_restore,fingerprint
        self.torch,self.np=torch,np;self.episode=episode;self.scene=episode['scene'];torch.set_num_threads(4)
        self.manifest=read(episode.get('manifest_path',RUN/'inputs'/self.scene/'manifest.json'))
        assert fingerprint_source(SOURCE)['sha256']==self.manifest['provenance']['source_sha256']
        self.Model,Camera,SampleCamera,CameraInfo,self.render=native_imports()
        from args import config_args
        old=sys.argv
        try:
            sys.argv=['native_args']+read(checked(self.manifest['native_config']))['argv'];self.args=config_args()
        finally:sys.argv=old
        parent=torch.load(checked(self.manifest['parent']),map_location='cpu',weights_only=False)
        assert parent['provenance']['torch_version']==str(torch.__version__)
        assert parent['provenance']['cuda_version']==torch.version.cuda
        assert not self.args.train_test_exp and self.args.start_diffusion_iter==7000
        self.parent_fingerprint=fingerprint(parent['gaussians'])
        self.g=self.Model(parent['gaussians']['extra']['max_sh_degree'],parent['gaussians']['extra']['optimizer_type'])
        owned_restore(self.g,parent['gaussians'],self.args.opt,'cuda')
        self.g.update_learning_rate(7001)
        self.params={name:getattr(self.g,name) for name in PARAMS}
        self.base={name:p.detach().clone() for name,p in self.params.items()}
        self.bg=torch.tensor([1,1,1] if self.args.white_background else [0,0,0],device='cuda',dtype=torch.float32)
        self.P={};self.preconditioner={}
        by_param={id(g['params'][0]):g for g in self.g.optimizer.param_groups}
        for name,p in self.params.items():
            group=by_param[id(p)];state=self.g.optimizer.state[p]
            step=float(state['step']);beta2=group['betas'][1]
            vhat=state['exp_avg_sq'].detach()/(1-beta2**step)
            rms=vhat.double().mean().sqrt().float()
            denom=vhat.sqrt()+CONTRACT['preconditioner_rms_damping']*rms+CONTRACT['preconditioner_epsilon']
            self.P[name]=(CONTRACT['preconditioner_lr_scale']*group['lr']/denom).detach()
            assert torch.isfinite(self.P[name]).all() and (self.P[name]>0).all()
            self.preconditioner[name]={'group':PARAMS[name],'native_lr':group['lr'],'parent_adam_step':step,
                'sqrt_vhat_rms':float(rms),'P_min':float(self.P[name].min()),'P_max':float(self.P[name].max())}
        parser=ProjectParser(self.manifest['training_dataset'],factor=1,normalize=True)
        train_plan=read(checked(self.manifest['plans']['train_registered']))
        assert np.allclose(parser.transform,train_plan['normalization']['estimated_world_to_normalized_world'],rtol=0,atol=1e-10)
        data=ProjectDataset(self.args,parser,'train',sparse_view=len(self.manifest['training_names']))
        assert parser.image_names==self.manifest['training_names']
        self.O=[]
        for item in data.data_list:
            batch=default_collate([item]);self.O.append((Camera(batch['cam_info']),batch['image'][0].permute(2,0,1).cuda()))
        self.Q=[];qplan=read(checked(self.manifest['plans']['teacher']))
        from PIL import Image
        for i,t in enumerate(qplan['targets']):
            assert t['image_name'] not in self.manifest['training_names'] and t['source_split']=='train'
            path=Path(qplan['prepared'])/t['processed_path'];assert digest(path)==t['processed_sha256']
            with Image.open(path) as im:rgb=np.asarray(im).copy()
            camera=SampleCamera(CameraInfo(i,i,np.asarray(t['K_colmap']),np.asarray(t['model_w2c']),t['image_name'],str(path),t['width'],t['height']))
            self.Q.append((camera,torch.from_numpy(rgb).permute(2,0,1).cuda().float()/255))
        assert len(self.Q)==12
        self.indices=episode.get('frame_indices',CONTRACT['default_frame_indices'])
        assert len(self.indices)>0 and len(set(self.indices))==len(self.indices) and all(0<=i<49 for i in self.indices)
        assert not set(self.indices)&{0,48},'Probe P must exclude real-RGB replacement anchors'
        pack=torch.load(episode['control_path'],map_location='cpu',weights_only=False)
        assert pack['parent_sha256']==self.manifest['parent']['sha256']
        assert len(pack['camera_infos'])==49
        self.Pcam=[SampleCamera(pack['camera_infos'][i]) for i in self.indices]
        self.N=len(self.indices)*3*480*720
        self.real_gradient,self.real_loss=self.loss_gradient(self.O,native=True)
        self.set_delta(None)
        self.q_parent=self.q_loss()
        self.set_delta(self.real_gradient)
        self.q_real=self.q_loss()
        self.set_delta(None)
        assert fingerprint(parent['gaussians'])==self.parent_fingerprint
        del parent
        self.identity={'scene':self.scene,'parent_sha256':self.manifest['parent']['sha256'],
            'teacher_plan_sha256':digest(checked(self.manifest['plans']['teacher'])),
            'control_sha256':digest(episode['control_path']),'frame_indices':self.indices,
            'contract_sha256':CONTRACT_SHA,'parameter_count':sum(p.numel() for p in self.params.values())}

    def set_delta(self,gradient):
        with self.torch.no_grad():
            for name,p in self.params.items():
                p.copy_(self.base[name] if gradient is None else self.base[name]-self.P[name]*gradient[name])

    def set_perturb(self,direction,epsilon,group=None):
        with self.torch.no_grad():
            for name,p in self.params.items():
                p.copy_(self.base[name]+epsilon*direction[name] if group is None or PARAMS[name]==group else self.base[name])

    def render_P(self):
        t=self.torch;images=[]
        for camera in self.Pcam:
            image=self.render(camera,self.g,self.args.pipe,self.bg,use_trained_exp=False)['render']
            image=t.nn.functional.interpolate(image[None],size=(480,720),mode='bilinear',align_corners=False)[0]
            images.append(image)
        return images

    def loss_gradient(self,views,native=False):
        from utils.loss_utils import l1_loss,ssim
        torch=self.torch;result={name:torch.zeros_like(p) for name,p in self.params.items()};total=0.
        for camera,target in views:
            image=self.render(camera,self.g,self.args.pipe,self.bg,use_trained_exp=False)['render']
            if image.shape!=target.shape:
                image=torch.nn.functional.interpolate(image[None],size=target.shape[-2:],mode='bilinear',align_corners=False)[0]
            if native:
                d=self.args.opt.lambda_dssim;loss=(1-d)*l1_loss(image,target)+d*(1-ssim(image,target))
            else:loss=.5*(image.double()-target.double()).square().mean()
            grads=torch.autograd.grad(loss,tuple(self.params.values()))
            total+=float(loss.detach())/len(views)
            for name,grad in zip(self.params,grads):result[name].add_(grad.detach()/len(views))
        assert math.isfinite(total) and all(torch.isfinite(g).all() for g in result.values())
        return result,total

    def q_loss(self):
        with self.torch.no_grad():
            return sum(float(.5*(self.render(c,self.g,self.args.pipe,self.bg,use_trained_exp=False)['render'].double()-y.double()).square().mean()) for c,y in self.Q)/len(self.Q)

    def one_step(self,video,need_q_gradient=False):
        y=normalize_video(video).to('cuda');self.set_delta(None)
        gp,lp=self.loss_gradient(list(zip(self.Pcam,[y[i] for i in self.indices])))
        mixed={n:self.real_gradient[n]+CONTRACT['probe_lambda']*gp[n] for n in self.params}
        self.set_delta(mixed)
        if need_q_gradient:gq,q=self.loss_gradient(self.Q)
        else:gq=None;q=self.q_loss()
        step_stats={}
        for group in ('A','G','O'):
            names=[n for n in self.params if PARAMS[n]==group]
            step_stats[group]={'generated_gradient_l2':math.sqrt(sum(float(gp[n].double().square().sum()) for n in names)),
                'parameter_update_l2':math.sqrt(sum(float((self.P[n]*mixed[n]).double().square().sum()) for n in names))}
        self.set_delta(None)
        return {'q_loss':q,'p_loss':lp,'groups':step_stats},gq

    def jvp(self,direction,epsilon,group=None):
        with self.torch.no_grad():
            self.set_perturb(direction,epsilon,group);plus=self.torch.stack(self.render_P())
            self.set_perturb(direction,-epsilon,group);minus=self.torch.stack(self.render_P())
            self.set_delta(None)
        return (plus-minus)/(2*epsilon)

    def gradient(self,video,group_diagnostics=True):
        torch=self.torch;y=normalize_video(video).to('cuda')
        plus,gq=self.one_step(y,True)
        direction={n:self.P[n]*gq[n] for n in self.params}
        relative=max(float(direction[n].double().square().mean().sqrt())/
                     max(float(self.base[n].double().square().mean().sqrt()),CONTRACT['parent_parameter_denominator_floor']) for n in self.params)
        if relative<=0 or not math.isfinite(relative):raise ValueError('Zero/nonfinite teacher vector')
        epsilon=CONTRACT['jvp_relative_parameter_rms']/relative
        coarse=self.jvp(direction,epsilon);fine=self.jvp(direction,epsilon/2)
        fine_norm=float(fine.double().norm());error=float((fine-coarse).double().norm())/max(fine_norm,1e-30)
        cosine=float((fine.double()*coarse.double()).sum()/(fine.double().norm()*coarse.double().norm()).clamp_min(1e-30))
        gsmall=(CONTRACT['probe_lambda']/self.N)*fine
        gradient=torch.zeros_like(y);gradient[self.indices]=gsmall
        assert torch.isfinite(gradient).all()
        groups={}
        if group_diagnostics:
            for group in ('A','G','O'):
                gj=self.jvp(direction,epsilon/2,group)*CONTRACT['probe_lambda']/self.N
                groups[group]={'pixel_credit_l2':float(gj.double().norm()),
                    'credit_cosine_with_all':float((gj.double()*gsmall.double()).sum()/(gj.double().norm()*gsmall.double().norm()).clamp_min(1e-30)),
                    'preconditioned_Q_vector_l2':math.sqrt(sum(float(direction[n].double().square().sum()) for n in direction if PARAMS[n]==group))}
        receipt={'status':'PASS','identity':self.identity,'contract':CONTRACT,'preconditioner':self.preconditioner,
            'q_parent':self.q_parent,'q_real_only':self.q_real,'q_plus':plus['q_loss'],
            'teacher_reward':self.q_real-plus['q_loss'],'real_loss':self.real_loss,'generated_probe_loss':plus['p_loss'],
            'step_groups':plus['groups'],'pixel_credit_groups':groups,
            'jvp_epsilon':epsilon,'jvp_half_step_relative_l2':error,'jvp_half_step_cosine':cosine,
            'jvp_stability_pass':error<=CONTRACT['jvp_stability_relative_l2'] and cosine>=CONTRACT['jvp_stability_cosine'],
            'raw_gradient_l2':float(gradient.double().norm()),'raw_gradient_rms':float(gradient.double().square().mean().sqrt()),
            'nonzero_P_frames':self.indices,'teacher_rgb_used_by_generator':False,'test_access':False}
        receipt['probe_P_excludes_real_anchor_indices']=[0,48]
        receipt['teacher_absent_from_parent_initializer_and_GS_updates']=True
        return gradient,receipt

    def gate(self,video):
        """Independent derivative checks rebuild phi'(Y±delta), no reused gQ/Jv."""
        torch=self.torch;y=normalize_video(video).to('cuda');gradient,receipt=self.gradient(y)
        max_grad=float(gradient.abs().max())
        if max_grad<=0:raise ValueError('No pixel teaching signal')
        direction=gradient/max_grad
        baseline=[self.one_step(y)[0]['q_loss'] for _ in range(CONTRACT['numerical_baseline_repeats'])]
        noise=max(baseline)-min(baseline);analytic=float((gradient.double()*direction.double()).sum())
        checks=[]
        for eps in CONTRACT['Y_fd_epsilons']:
            p=self.one_step(y+eps*direction)[0]['q_loss'];m=self.one_step(y-eps*direction)[0]['q_loss']
            fd=(p-m)/(2*eps)
            allowance=CONTRACT['Y_fd_relative_tolerance']*max(abs(analytic),abs(fd))+CONTRACT['Y_fd_noise_multiplier']*noise/eps
            checks.append({'epsilon':eps,'analytic':analytic,'finite_difference':fd,'absolute_error':abs(fd-analytic),
                           'allowance':allowance,'pass':fd>0 and abs(fd-analytic)<=allowance})
        moved=self.one_step(y-CONTRACT['descent_max_pixel_change']*direction)[0]['q_loss']
        improvement=min(baseline)-moved
        resolved=analytic*min(CONTRACT['Y_fd_epsilons'])>CONTRACT['Y_fd_noise_multiplier']*noise
        passed=(receipt['jvp_stability_pass'] and resolved and sum(c['pass'] for c in checks)>=CONTRACT['Y_fd_required_passes']
                and improvement>CONTRACT['descent_noise_multiplier']*noise)
        receipt.update(status='PASS' if passed else 'FAIL',mathematical_gate_pass=passed,
            independent_Y_checks=checks,baseline_Q_repeats=baseline,baseline_Q_spread=noise,
            signal_resolved=resolved,descent_Q=moved,descent_improvement=improvement,
            descent_max_pixel_change=CONTRACT['descent_max_pixel_change'],
            interpretation='Local smooth-region finite differences; not full reconstruction quality or generalization')
        return gradient,receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',required=True);p.add_argument('--video',required=True)
    p.add_argument('--output',required=True);p.add_argument('--mode',choices=['gate','feedback','reward'],default='gate')
    a=p.parse_args();import torch
    episode=read(a.episode);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    episode_sha=digest(a.episode);video_sha=digest(a.video)
    native_imports();video=normalize_video(torch.load(a.video,map_location='cpu',weights_only=False));probe=PixelFeedback(episode)
    if a.mode=='reward':
        plus,_=probe.one_step(video);gradient=None
        receipt={'status':'PASS','identity':probe.identity,'contract':CONTRACT,'q_parent':probe.q_parent,
            'q_real_only':probe.q_real,'q_plus':plus['q_loss'],'teacher_reward':probe.q_real-plus['q_loss'],
            'step_groups':plus['groups'],'test_access':False}
    elif a.mode=='gate':gradient,receipt=probe.gate(video)
    else:
        gate=read(episode['gate_receipt'])
        assert gate['status']=='PASS' and gate['mathematical_gate_pass']
        for key in ('scene','parent_sha256','teacher_plan_sha256','control_sha256','frame_indices','contract_sha256'):
            assert gate['identity'][key]==probe.identity[key],('Gate does not cover episode',key)
        gradient,receipt=probe.gradient(video)
        if not receipt['jvp_stability_pass']:receipt.update(status='FAIL',failure='Fresh pixel-credit JVP instability')
    receipt.update(mode=a.mode,episode_sha256=episode_sha,video_sha256=video_sha,utc=utc(),
        elapsed_seconds=time.monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    if gradient is not None:
        from scripts.gsfixer_reproduction_20261012.runtime.state import atomic_torch
        receipt['gradient']=atomic_torch(out/'pixel_gradient.pt',{'pixel_gradient':gradient.detach().cpu(),
            'video_sha256':video_sha,'episode_sha256':episode_sha,'contract_sha256':CONTRACT_SHA,
            'raw_gradient_rms':receipt['raw_gradient_rms']})
    write(out/'receipt.json',receipt);print(json.dumps(receipt))
    if receipt['status']!='PASS':sys.exit(2)

if __name__=='__main__':main()
