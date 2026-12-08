"""No exposure fitting/cropping. Uniform uint8 RGB PSNR/SSIM, LPIPS-VGG v0.1."""
import math
import torch
from .common import native_imports

class Metric:
    def __init__(self):
        native_imports()
        from utils.loss_utils import ssim
        import lpips
        self.ssim=ssim;self.lpips=lpips.LPIPS(net='vgg',version='0.1').cuda().eval().requires_grad_(False)
    @torch.no_grad()
    def __call__(self,a,b):
        a,b=a.cuda()[None].float(),b.cuda()[None].float()
        mse=float((a-b).square().mean());assert mse>0 and math.isfinite(mse)
        return dict(mse=mse,psnr=-10*math.log10(mse),ssim=float(self.ssim(a,b)),lpips_vgg=float(self.lpips(a*2-1,b*2-1)))

def sharpness(x):
    # A descriptive texture-loss proxy, not a replacement for accuracy against GT.
    return float((x[:,1:]-x[:,:-1]).abs().mean()+(x[:,:,1:]-x[:,:,:-1]).abs().mean())
