"""GSFixer public image-metric protocol; original upstream files are vendored unchanged."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROTOCOL = 'gsfixer_public_png_vgg01_19e02169_v1'

def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class Metrics:
    def __init__(self, device='cpu', threads=2, cache=None):
        if cache:
            os.environ['TORCH_HOME'] = str(cache)
        import torch
        import torchvision.transforms.functional as tf
        from PIL import Image
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch, self.tf, self.Image = torch, tf, Image
        self.device = device
        upstream = HERE/'official/Reconstruction'
        source = json.loads((HERE/'official_source.json').read_text())
        for f in source['files']:
            assert hashlib.sha256((HERE/'official'/f['path']).read_bytes()).hexdigest() == f['sha256']
        cache = Path(os.environ['TORCH_HOME'])/'hub/checkpoints'
        # Never let torchvision/torch.hub silently download a replacement.
        for name in ['vgg16-397923af.pth', 'vgg.pth']:
            assert (cache/name).is_file(), str(cache/name)
        sys.path.insert(0, str(upstream))
        from lpipsPyTorch.modules.lpips import LPIPS
        self.perceptual = LPIPS(net_type='vgg', version='0.1').to(device).eval()
        self.perceptual.requires_grad_(False)
        self.psnr = load_file('official_image_utils', upstream/'utils/image_utils.py').psnr
        self.ssim = load_file('official_loss_utils', upstream/'utils/loss_utils.py').ssim

    def read(self, p):
        # Exact public metrics.py operation: PIL -> to_tensor -> first 3 channels.
        im = self.Image.open(p)
        assert im.mode in ('RGB', 'RGBA'), ('non-RGB input requires audit', p, im.mode)
        return self.tf.to_tensor(im).unsqueeze(0)[:, :3, :, :].to(self.device)

    def __call__(self, pred, target):
        x, y = self.read(pred), self.read(target)
        assert x.shape == y.shape, ('shape mismatch; no implicit resize/crop', x.shape, y.shape)
        with self.torch.inference_mode():
            p = float(self.psnr(x,y).mean())
            s = float(self.ssim(x,y))
            l = float(self.perceptual(x,y).mean())
        import math
        assert not math.isnan(p) and math.isfinite(s) and math.isfinite(l)
        return dict(psnr=p, ssim=s, lpips=l, width=x.shape[-1], height=x.shape[-2],
                    metric_protocol=PROTOCOL, input_range='0..1', image_domain='saved_RGB',
                    mask='none', crop='none', resize='none',precision='FP32_TF32_disabled')
