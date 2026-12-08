"""Independent p4 loader/camera/renderer, in its original environment/process."""
import argparse
from types import SimpleNamespace
import numpy as np
import torch
from .common import *

def run(task):
    environment()
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v2.entry import configure
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v1.entry import activate
    configure();activate()
    from p4.train import load_backend,_restore_gaussian_parameters,default_pipeline,build_render_camera
    case=next(c for c in read(RUN/'planning/cases.json') if c['task']==task)
    plan=read(RUN/'planning/scenes.json')[case['scene']]
    if plan['kind']!='p4':return
    folder=RUN/'cases'/task/'independent_p4';folder.mkdir(parents=True,exist_ok=True)
    backend=load_backend();opt=SimpleNamespace(**plan['parent_protocol']['optimizer'])
    parent=torch.load(checked(plan['parent']),map_location='cpu',weights_only=False)
    g=backend.GaussianModel(3);g._exposure=torch.nn.Parameter(torch.eye(3,4,device='cuda')[None].repeat(len(plan['splits']['train_registered']),1,1),requires_grad=False)
    g.pretrained_exposures=None;g.restore(_restore_gaussian_parameters(torch,parent['gaussians']),opt)
    rows=[]
    for i,c in enumerate(plan['splits']['train_registered'][:2]+plan['splits']['validation'][:2]):
        cam=build_render_camera(c['w2c'],c['K'],c['width'],c['height'],torch)
        with torch.no_grad():rgb=backend.render(cam,g,default_pipeline(),torch.zeros(3,device='cuda'),use_trained_exp=False)['render'].cpu().numpy()
        dest=folder/f'{i}.npz';np.savez(dest,rgb=rgb,world_view=cam.world_view_transform.cpu().numpy(),projection=cam.projection_matrix.cpu().numpy())
        rows.append(dict(camera=c,result=pointer(dest)))
    write(folder/'complete.json',dict(status='PASS',rows=rows,parent=plan['parent'],gpu=torch.cuda.get_device_name(),scope='Independent render reference; not new training'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args();run(a.task)
