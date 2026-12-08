"""Import an existing 7k world without renormalizing its cameras or Adam state."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from .common import *
from scripts.gsfixer_reproduction_20261012.runtime.state import ReplayDataLoader, StatefulRegSet, tree_to

def info(c):
    from utils.camera_utils import CameraInfo
    return CameraInfo(c['uid'],c['colmapid'],np.array(c['K']),np.array(c['w2c']),
                      c['image_name'],c['image_path'],c['width'],c['height'])

class Dataset:
    def __init__(self, rows):
        self.indices=np.arange(len(rows));self.parser=SimpleNamespace(image_paths=[r['image_path'] for r in rows])
        self.data_list=[]
        for c in rows:
            checked(c['rgb'])
            im=np.array(Image.open(c['image_path']).convert('RGB'),copy=True)
            assert im.shape==(c['height'],c['width'],3)
            self.data_list.append(dict(cam_info=info(c),image=torch.from_numpy(im).float()/255,image_name=c['image_name']))
    def __len__(self):return len(self.data_list)
    def __getitem__(self,i):return self.data_list[i]

class PairedRegSet(StatefulRegSet):
    """Native randperm sampling with an isolated, serialized RNG shared across arms."""
    def __init__(self):
        self.generator=torch.Generator().manual_seed(43)
        super().__init__()
    def draw_order(self):
        self.order=torch.randperm(len(self.data),generator=self.generator).tolist();self.cursor=0
    def populate(self, data):self.data.extend(data);self.draw_order()
    def __next__(self):
        if not self.data:raise StopIteration
        if self.order is None or self.cursor>=len(self.order):self.draw_order()
        i=self.order[self.cursor];self.cursor+=1;return self.data[i]
    def state_dict(self,include_data=True):
        result=super().state_dict(include_data);result['independent_rng']=self.generator.get_state();return result
    def load_state_dict(self,state):
        super().load_state_dict(state)
        if 'independent_rng' in state:self.generator.set_state(state['independent_rng'])

class Scene:
    def __init__(self,args,plan,output):
        from datasets.gaussian_model import GaussianModel
        self.args=args;self.plan=plan;self.model_path=str(output/'native_model');self.outpaint_type='sparse'
        # Only registered training RGB is loaded by the optimizer/generator.
        self.trainset=Dataset(plan['splits']['train_registered']);self.valset=Dataset([])
        self.parser=self.trainset.parser;self.cameras_extent=plan['cameras_extent'];self.scene_scale=self.cameras_extent
        self.gaussians=GaussianModel(3);self.regset=PairedRegSet()
        self.trainloader=ReplayDataLoader(self.trainset,batch_size=1,shuffle=True,num_workers=4,persistent_workers=True,pin_memory=True)
        self.renderloader=ReplayDataLoader(self.trainset,batch_size=1,shuffle=False,num_workers=4,persistent_workers=True,pin_memory=True)
        self.valloader=ReplayDataLoader(self.valset,batch_size=1,shuffle=False,num_workers=1)
        self.trainloader_iter=iter(self.trainloader);self.renderloader_iter=iter(self.renderloader);self.valloader_iter=iter(self.valloader)
        self.real_draw=7000
    def getTrainInstant(self):
        # The sampler remains native randperm. Densification in one arm must
        # not change the other arms' next real image through a shared RNG.
        self.real_draw+=1
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(43+self.real_draw)
            try:return next(self.trainloader_iter)
            except StopIteration:
                self.trainloader_iter=iter(self.trainloader);return next(self.trainloader_iter)
    def save(self,iteration):
        dest=Path(self.model_path)/'point_cloud'/f'iteration_{iteration}'/'point_cloud.ply'
        dest.parent.mkdir(parents=True,exist_ok=True);self.gaussians.save_ply(str(dest))

def import_parent(scene,plan,args):
    """Keep all six parameter groups and Adam history, including non-7000 Adam count."""
    from scripts.gsfixer_reproduction_20261012.runtime.state import restore_gaussians,capture_gaussians,restore_rng
    from scripts.gsfixer_multimode_reconstruction_20261023.common import equal_state
    saved=torch.load(checked(plan['parent']),map_location='cpu',weights_only=False)
    g=scene.gaussians
    if plan['kind']=='native':
        restore_gaussians(g,saved['gaussians'],args.opt,'cuda')
        assert equal_state(saved['gaussians'],capture_gaussians(g))
        for name in ('trainloader','renderloader'):
            iterator=getattr(scene,name).load_state_dict(saved['loaders'][name]);setattr(scene,name+'_iter',iterator)
        original_steps=saved['runtime']['optimizer_updates'];rng=saved['rng']
    else:
        cap=saved['gaussians'];g._exposure=torch.nn.Parameter(torch.eye(3,4,device='cuda')[None].repeat(len(scene.trainset),1,1),requires_grad=False)
        g.exposure_mapping={c['image_name']:i for i,c in enumerate(plan['splits']['train_registered'])};g.pretrained_exposures=None
        # Native restore delegates Adam state placement (CPU scalar steps) to PyTorch.
        values=tuple(v if isinstance(v,dict) and 'param_groups' in v else tree_to(v,'cuda') for v in cap)
        g.restore(values,args.opt);assert equal_state(cap,g.capture())
        # Continue the unconsumed parent real-camera queue in its exact stored order.
        order=list(saved['remaining_camera_indices']);used=[i for i in range(len(scene.trainset)) if i not in order]
        iterator=scene.trainloader._last_iterator;iterator.order=used+order;iterator.cursor=len(used)
        original_steps=int(plan['parent_adam_steps'][0]);old_rng=saved['rng']
        rng=dict(python=old_rng['python'],numpy=old_rng['numpy'],torch_cpu=old_rng['torch'],torch_cuda=old_rng['cuda'])
    assert type(g.optimizer) is torch.optim.Adam
    steps=sorted({float(v['step']) for v in g.optimizer.state.values()});assert steps==plan['parent_adam_steps']
    restore_rng(rng)
    return dict(parent=plan['parent'],parent_adam_steps=steps,parent_native_updates=original_steps,
                gaussian_adam_exact=True,world_renormalized=False,registered_train_names=[r['image_name'] for r in plan['splits']['train_registered']])

