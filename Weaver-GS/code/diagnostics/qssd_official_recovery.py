"""Official pretrained IQA networks, inference-only dependency adapters."""
import ast,sys,types
from pathlib import Path
import torch,torch.nn.functional as F,numpy as np
HOME=Path('/workspace/owner_b');WEIGHTS=HOME/'pretrained/qss_official';REPOS=HOME/'code/qss-official'
def register_camera_type():
 from typing import NamedTuple
 src=Path('/workspace/owner_a/project/Project_4/vendor/gsfixer_20261012/project_v1/Reconstruction/utils/camera_utils.py')
 cls=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='CameraInfo')
 m=types.ModuleType('utils.camera_utils');m.__dict__.update(NamedTuple=NamedTuple,np=np)
 exec(compile(ast.Module(body=[cls],type_ignores=[]),str(src),'exec'),m.__dict__);sys.modules[m.__name__]=m
class CrossScore:
 def __init__(self):
  repo=REPOS/'CrossScore';sys.path.insert(0,str(repo))
  from transformers import Dinov2Config,Dinov2Model
  from omegaconf import OmegaConf
  from utils.io.images import ImageNetMeanStd
  from model.cross_reference import CrossReferenceNet
  from model.positional_encoding import MultiViewPosionalEmbeddings
  checkpoint=torch.load(WEIGHTS/'CrossScore/CrossScore-v1.0.0.ckpt',map_location='cpu',weights_only=False)
  cfg=OmegaConf.create(checkpoint['hyper_parameters']);cfg.model.backbone.from_pretrained=str(WEIGHTS/'facebook/dinov2-small')
  # Execute the official network class verbatim. Omit training/Lightning imports only.
  src=repo/'task/core.py';node=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='CrossScoreNet')
  env=dict(torch=torch,Dinov2Config=Dinov2Config,Dinov2Model=Dinov2Model,ImageNetMeanStd=ImageNetMeanStd,CrossReferenceNet=CrossReferenceNet,MultiViewPosionalEmbeddings=MultiViewPosionalEmbeddings)
  exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),env)
  self.model=env['CrossScoreNet'](cfg)
  sd=checkpoint['state_dict'];assert all(k.startswith('model.') for k in sd)
  self.model.load_state_dict({k[6:]:v for k,v in sd.items()},strict=True);self.model.cuda().eval().requires_grad_(False)
  self.config=OmegaConf.to_container(cfg,resolve=True)
 @torch.no_grad()
 def __call__(self,image,refs):
  from torchvision.transforms.v2.functional import resize
  query=resize(image.permute(2,0,1)[None].cuda(),[518],antialias=True)
  ref=resize(refs.cuda(),[518],antialias=True)[None]
  result=self.model(query,ref,False,0,True)['score_map_ref_cross'].float()
  assert torch.isfinite(result).all()
  return float(result.mean()),dict(valid_fraction=1.,map_min=float(result.min()),map_max=float(result.max()),reference_count=len(refs))
class PRIQA:
 def __init__(self):
  repo=REPOS/'PR-IQA';sys.path.insert(0,str(repo))
  from pr_iqa.model import PRIQA as Net
  from pr_iqa.partial_map import FeatureMetric
  orig=torch.hub.load
  def pinned(repo_or_dir,model,*args,**kw):
   if str(repo_or_dir)=='facebookresearch/dinov2' and model=='dinov2_vits14':
    code='/workspace/owner_a/code/dinov2-releases/7764ea0f912e53c92e82eb78a2a1631e92725fc8'
    m=orig(code,model,source='local',pretrained=False);m.load_state_dict(torch.load(WEIGHTS/'Meta/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True),strict=True);return m
   if str(repo_or_dir)=='andrehuang/loftup' and model=='loftup_dinov2s':
    m=orig(str(repo/'submodules/loftup'),model,source='local',pretrained=False);m.load_state_dict(torch.load(WEIGHTS/'haiwen/loftup-dinov2s/pytorch_model.bin',map_location='cpu',weights_only=True),strict=True);return m
   raise RuntimeError('Unpinned model request: '+str((repo_or_dir,model)))
  torch.hub.load=pinned
  try:self.metric=FeatureMetric(img_size=224,use_vggt=True,use_loftup=True,vggt_weights=str(WEIGHTS/'facebook/VGGT-1B')).cuda().eval()
  finally:torch.hub.load=orig
  self.model=Net.from_pretrained(str(WEIGHTS/'kakaomacao/PR-IQA')).cuda().eval().requires_grad_(False)
  self.metric.requires_grad_(False)
  self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
 @torch.no_grad()
 def __call__(self,image,refs):
  # Official nearest-reference partial map: geometry, overlap and dense prediction.
  query=image.permute(2,0,1)[None].cuda();reference=refs[:1].cuda()
  small=F.interpolate(torch.cat([query,reference]),size=(224,224),mode='bilinear',align_corners=False)
  _,mask,partial,_=self.metric(device='cuda',images=small,return_overlap_mask=True,return_score_map=True,partial_generation=True)
  assert mask is not None and partial is not None
  mask=F.interpolate(mask[0].float()[None,None],size=(256,256),mode='nearest')
  partial=F.interpolate(partial[0].float().clamp(0,1)[None,None],size=(256,256),mode='bilinear',align_corners=False)
  assert torch.isfinite(mask).all() and torch.isfinite(partial).all()
  zero_overlap = bool(mask.sum() == 0)
  def pyramid(x):return (x,*[F.interpolate(x,scale_factor=s,mode='nearest') for s in (.5,.25,.125)])
  gen=(F.interpolate(query,size=(256,256),mode='bilinear',align_corners=False,antialias=True)-self.mean)/self.std
  ref=(F.interpolate(reference,size=(256,256),mode='bilinear',align_corners=False,antialias=True)-self.mean)/self.std
  with torch.autocast('cuda',dtype=torch.bfloat16):out=self.model(partial.repeat(1,3,1,1),gen,ref,*pyramid(mask),*pyramid(torch.ones_like(mask)),*pyramid(torch.ones_like(mask)))
  out=out.float();assert torch.isfinite(out).all()
  # Raw learned quality retains between-image calibration. Official minmax01 is
  # a display transform; applying it separately before ranking loses that scale.
  score=aggregate_quality(out,mask)
  return float(score),dict(valid_fraction=float(mask.mean()),map_min=float(out.min()),map_max=float(out.max()),reference_count=1,full_map_mean=float(out.mean()),display_minmax_applied=False,zero_overlap_fallback=zero_overlap,aggregation='raw_full_map_mean' if zero_overlap else 'raw_valid_overlap_mean')


def aggregate_quality(out,mask):
 # Preserve every previously defined score exactly. For an empty support mask,
 # use the official dense predictor output, never zero/GT/another scorer.
 assert torch.isfinite(out).all() and torch.isfinite(mask).all()
 assert (mask >= 0).all()
 return (out*mask).sum()/mask.sum() if bool(mask.sum()>0) else out.mean()
