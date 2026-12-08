from pathlib import Path
import os
from scripts.teachgs_20261020.controller import read, write, append, digest, utc
from scripts.gsfixer_joint_denoising_20261021.common import pointer, checked, save_torch, cpu_tree

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'runs/consistency_gs_perceptual_20261025'
GROUPS = {'P0A': {'weight':0.,'seed':20261023,'replicate':'A'},
          'P1A': {'weight':1.,'seed':20261023,'replicate':'A'},
          'P0B': {'weight':0.,'seed':20261025,'replicate':'B'},
          'P1B': {'weight':1.,'seed':20261025,'replicate':'B'}}
WEIGHTS = {g:v['weight'] for g,v in GROUPS.items()}
TASK_COUNT=48
VGG_PATH=ROOT/'.cache/torch/hub/checkpoints/vgg16-397923af.pth'
def schedule_path(group):return RUN/'planning'/('schedule_'+GROUPS[group]['replicate']+'.json')
REFERENCE = ROOT/'runs/gsfixer_multimode_weight_sweep_20261023'
CAP_SECONDS = 259200
OLD = ROOT/'runs/gsfixer_multimode_20261023'
SOURCE = ROOT/'vendor/gsfixer_20261012/project_v1/Reconstruction'
TRAIN = ('Re10k-1', 'DL3DV-2', 'Waymo-405841', 'S2-Barn')
VALIDATION = ('S2-kitchen', 'S2-KITTI360-0000-0128-0367')
SEED = 20261023
GEN_SEEDS = (42, 2026)
S2 = ROOT/'runs/stage2_generalization_20261011/v1/results'

def native_imports():
    # Import once, then verify origin; the old ABC helper rejects re-entry.
    import sys
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TORCH_HOME=str(ROOT/'.cache/torch'))
    for p in (SOURCE, SOURCE/'gsfixer/vggt'):
        if str(p) not in sys.path: sys.path.insert(0, str(p))
    import utils.loss_utils, gaussian_renderer, utils.camera_utils
    for module in (utils.loss_utils, gaussian_renderer, utils.camera_utils):
        assert Path(module.__file__).resolve().is_relative_to(SOURCE.resolve())

def allocated():
    assert os.environ.get('SLURM_JOB_ID'), 'GPU work needs a Slurm allocation'
    import torch
    device=torch.cuda.get_device_name(0)
    phase=os.environ.get('TEACHGS_STAGE','')
    expected='A40' if phase.startswith(('generate','sensitivity')) else 'A800'
    assert expected in device, (expected,device)
    assert torch.cuda.device_count()==1, 'Each task uses exactly one GPU'

def deterministic():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False

def folder(pair, mode):
    return RUN/'data'/pair/mode

class Segment:
    def __new__(cls, path):
        from scripts.gsfixer_joint_denoising_20261021 import common as impl
        impl.RUN = RUN
        obj = impl.Segment(path)
        original = obj.save
        def save(progress, reason):
            receipt = original(progress, reason)
            # Endpoints have separate hardlinks; retain two rolling states.
            files = sorted((obj.folder/'checkpoints').glob('state_*.pt'))
            for p in files[:-2]:
                assert p.resolve().is_relative_to(RUN.resolve())
                p.unlink()
            return receipt
        obj.save = save
        return obj

def sampler(out, features=False):
    from scripts.gsfixer_joint_denoising_20261021 import sampler as module
    from scripts.gsfixer_joint_denoising_20261021 import common as original
    original.native_imports = native_imports
    module.native_args = original.native_args
    native_imports()
    return module.FrozenSampler('Re10k-1', out, native=features)
