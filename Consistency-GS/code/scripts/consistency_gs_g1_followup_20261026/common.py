from pathlib import Path
import os
from scripts.teachgs_20261020.controller import read, write, append, digest, utc
from scripts.gsfixer_joint_denoising_20261021.common import pointer, checked, save_torch, cpu_tree

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'runs/consistency_gs_g1_followup_20261026'
GROUPS = {'G1_A':(0.,20261023),'G1_B':(0.,20261025)}
WEIGHTS = {k:v[0] for k,v in GROUPS.items()}
REFERENCE = ROOT/'runs/gsfixer_multimode_weight_sweep_20261023'
CAP_SECONDS = 259200
PREDECESSOR = ROOT/'runs/consistency_gs_scale_reconstruction_20261026'
SCALE = ROOT/'runs/consistency_gs_scale_20261025'
def verify_freeze():
    frozen=read(RUN/'planning/source_freeze.json')
    assert frozen['protocol_sha256']==digest(RUN/'protocol.json')
    for path,sha in frozen['files'].items():
        assert digest(ROOT/path)==sha,path
def updates():
    return read(RUN/'protocol.json')['updates_per_model']
OLD = ROOT/'runs/gsfixer_multimode_20261023'
PREVIOUS_GS = ROOT/'runs/gsfixer_multimode_reconstruction_20261023'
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
    assert 'A800' in torch.cuda.get_device_name(0), 'This sweep requires matched A800 hardware'
    assert torch.cuda.device_count()==1, 'Each independent trajectory must see exactly one GPU'
    write(RUN/'hardware'/f'{os.environ["SLURM_JOB_ID"]}_{os.getpid()}.json',dict(
        status='PASS',job=os.environ['SLURM_JOB_ID'],pid=os.getpid(),gpu=torch.cuda.get_device_name(0),
        gpu_count=1,capability=list(torch.cuda.get_device_capability(0)),
        total_memory=torch.cuda.get_device_properties(0).total_memory,utc=utc()))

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
