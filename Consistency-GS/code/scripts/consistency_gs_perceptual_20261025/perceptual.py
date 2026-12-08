"""Frozen ImageNet VGG16 features; the predicted RGB stays differentiable."""
import torch
from torch.utils.checkpoint import checkpoint
from .common import VGG_PATH, checked, read, RUN

class VGGFeatures(torch.nn.Module):
    layers=(3,8,15,22)  # relu1_2, relu2_2, relu3_3, relu4_3
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16
        receipt=read(RUN/'planning/vgg.json');checked(receipt)
        model=vgg16(weights=None)
        model.load_state_dict(torch.load(VGG_PATH,map_location='cpu',weights_only=False))
        self.features=model.features[:23].eval().requires_grad_(False)
        for layer in self.features:
            if isinstance(layer,torch.nn.ReLU):layer.inplace=False
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.eval().requires_grad_(False)

    def frame_loss(self,pred,target):
        # Both tensors are the same full-resolution physical camera, RGB [0,1].
        x=(pred.float()-self.mean)/self.std
        with torch.no_grad():y=(target.float()-self.mean)/self.std
        result=x.new_zeros(())
        for i,layer in enumerate(self.features):
            x=layer(x)
            with torch.no_grad():y=layer(y)
            if i in self.layers:result=result+(x-y).abs().mean()/len(self.layers)
        return result

    def forward(self,rgb,gt,indices):
        assert rgb.shape==gt.shape and len(indices)>0
        # Checkpoint each full spatial frame's VGG, never decode VAE frames
        # independently. This retains the full temporal VAE graph upstream.
        total=rgb.new_zeros(())
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            for i in indices:
                total=total+checkpoint(self.frame_loss,rgb[i:i+1],gt[i:i+1],use_reentrant=False)
        return total/len(indices)

def select_mu(rows):
    """Training-only predeclared rule: median ratio .20, each probe <=.50."""
    import math, statistics
    ratios=[]
    for r in rows:
        a,b=r['repair_lora_norm'],r['perceptual_lora_norm']
        assert math.isfinite(a) and math.isfinite(b) and a>0 and b>0
        ratios.append(a/b)
    assert len(rows)==4
    mu=min(.20*statistics.median(ratios),.50*min(ratios))
    assert math.isfinite(mu) and mu>0
    return float(mu)
