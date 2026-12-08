"""Prepare a sparse 7k defect model with the unchanged p4 trainer, never a 30k evaluation."""
import os, time
from .common import *

def configure():
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v2.entry import configure as git
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v1.entry import activate
    git();activate()

def run(scene):
    allocated();configure()
    from p4 import train as p4
    import torch
    info=read(RUN/'planning/assets.json')['scenes'][scene]
    out=RUN/'parents'/scene/'model';seg=Segment(RUN/'parents'/scene)
    args=p4.make_parser().parse_args(['--dataset',info['dataset'],'--output',str(out),
        '--iterations','7000','--seed','43','--checkpoint-iterations','7000','--checkpoint-every','500',
        '--max-seconds',str(max(1,float(os.environ['TEACHGS_SOFT_SECONDS'])-150))]+
        (['--resume'] if (out/'checkpoints/latest.pth').exists() else []))
    # If already trained, preserve its output and export the exact complete state.
    status=read(out/'training_status.json') if (out/'training_status.json').exists() else {}
    if status.get('status')!='complete':status=p4.train(args)
    ptr=pointer(out/'checkpoints/latest.pth')
    if status['status']!='complete':
        seg.state={'parent_checkpoint':ptr,'iteration':status['iteration']};seg.save(seg.state,'Native full Gaussian/Adam/RNG safe boundary');return 75
    payload=torch.load(checked(ptr),map_location='cpu',weights_only=False)
    assert payload['iteration']==7000 and payload['reason']=='complete'
    backend=p4.load_backend();g=backend.GaussianModel(3)
    captured=payload['gaussians'];g.active_sh_degree=int(captured[0])
    for key,value in zip(('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity'),captured[1:7]):
        setattr(g,key,torch.nn.Parameter(value.detach().cuda(),requires_grad=False))
    # Export AFTER the complete 7k checkpoint boundary, not the pre-density snapshot.
    ply=seg.folder/'complete_state_7000.ply';p4._atomic_ply(g,ply)
    export=pointer(ply)
    # Full tensor roundtrip ensures PLY preserves all render parameters and SH degree.
    restored=backend.GaussianModel(3);restored.load_ply(str(ply),use_train_test_exp=False)
    for key in ('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity'):
        assert torch.equal(getattr(g,key),getattr(restored,key)),key
    assert restored.active_sh_degree==g.active_sh_degree==3
    seg.finish(dict(scene=scene,iteration=7000,parent=ptr,sparse_ply=export,
        dataset=info['dataset'],initialization_source='sparse8 RGB colors; publisher SfM geometry',
        complete_optimizer_and_sampling=True,ply_render_tensor_roundtrip_exact=True,
        purpose='frozen defect input preparation, no downstream reconstruction comparison'))
    return 0

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);a=p.parse_args();raise SystemExit(run(a.scene))
