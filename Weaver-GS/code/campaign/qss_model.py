"""Frozen DINOv2 embeddings, small shared scoring head and masked matching.

Resizing/normalization is for feature extraction only. Selected RGB is always
retrieved from its original immutable candidate, not from these tensors.
"""
import torch
import torch.nn.functional as F


class QualityHead(torch.nn.Module):
    def __init__(self, features=768 * 5 + 8):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(features, 128), torch.nn.GELU(),
            torch.nn.Linear(128, 32), torch.nn.GELU(),
            torch.nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)


@torch.no_grad()
def predict_scores(model, vectors, mean, std, input_mask=None, *, device="cpu"):
    """Apply the feature statistics and ablation mask saved with this head."""
    x = (vectors.to(device) - mean.to(device)) / std.to(device)
    if input_mask is not None:
        x = x * input_mask.to(device)
    return model(x).cpu()


def pairwise_loss(score_a, score_b, label, weight):
    assert torch.all(weight >= 0)
    losses = F.softplus(-label * (score_a - score_b))
    return (losses * weight).sum() / weight.sum().clamp_min(1e-8)


class DinoFeatures:
    def __init__(self,path,device='cuda'):
        from qss_prepare import DINO_CODE
        self.model=torch.hub.load(str(DINO_CODE),'dinov2_vitb14',source='local',pretrained=False)
        self.model.load_state_dict(torch.load(path/'dinov2_vitb14_pretrain.pth',map_location='cpu',weights_only=True),strict=True)
        self.model=self.model.eval().to(device)
        self.model.requires_grad_(False)
        self.device=device
    @torch.no_grad()
    def __call__(self,images):
        assert images.ndim==4 and images.shape[1]==3
        x=F.interpolate(images.to(self.device).float(),size=(336,504),mode='bilinear',align_corners=False)
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=str(self.device).startswith('cuda')):
            tokens=self.model.forward_features((x-mean)/std)
        return dict(cls=tokens['x_norm_clstoken'].float().cpu(),patch=F.normalize(tokens['x_norm_patchtokens'].float(),dim=-1).cpu())


def descriptor(candidate, defect, reference, camera_features, peers=None):
    assert camera_features.shape[-1] == 8
    comparison = peers if peers is not None else reference
    return torch.cat([candidate, defect, reference, candidate - defect,
                      candidate - comparison, camera_features], dim=-1)


@torch.no_grad()
def epipolar_correspondences(a,b,Ka,Kb,Ta,Tb,height=24,width=36):
    """Match defect-render DINO patches; epipolar + mutual + ambiguity masks.

    Cameras are world-to-camera matrices. Coordinates refer to the original
    720x480 image. Pure rotation uses angular reprojection rather than a zero F.
    No cross-view raw RGB difference is used. Missing reliable support returns
    an empty mask; callers must log it and use switch penalty only.
    """
    device=a.device
    Ka,Kb,Ta,Tb=[torch.as_tensor(x,device=device,dtype=torch.float32) for x in (Ka,Kb,Ta,Tb)]
    ys,xs=torch.meshgrid((torch.arange(height,device=device)+.5)*480/height,
                        (torch.arange(width,device=device)+.5)*720/width,indexing='ij')
    pixels=torch.stack([xs.flatten(),ys.flatten(),torch.ones(height*width,device=device)],-1)
    relative=Tb@torch.linalg.inv(Ta);R=relative[:3,:3];t=relative[:3,3]
    if torch.linalg.vector_norm(t)<1e-6:
        projected=(Kb@R@torch.linalg.inv(Ka)@pixels.T).T
        projected=projected[:,:2]/projected[:,2:].clamp_min(1e-8)
        admissible=torch.cdist(projected,pixels[:,:2])<22.
    else:
        tx=torch.zeros(3,3,device=device)
        tx[0,1]=-t[2];tx[0,2]=t[1];tx[1,0]=t[2];tx[1,2]=-t[0];tx[2,0]=-t[1];tx[2,1]=t[0]
        matrix=torch.linalg.inv(Kb).T@tx@R@torch.linalg.inv(Ka)
        lines=pixels@matrix.T
        distance=(lines@pixels.T).abs()/torch.linalg.vector_norm(lines[:,:2],dim=-1)[:,None].clamp_min(1e-8)
        admissible=distance<12.
    similarities=F.normalize(a.float(),dim=-1)@F.normalize(b.float(),dim=-1).T
    masked=similarities.masked_fill(~admissible,-torch.inf)
    best=masked.topk(2,dim=1);j=best.indices[:,0];i=torch.arange(len(a),device=device)
    back=masked.argmax(dim=0)
    valid=(back[j]==i)&(best.values[:,0]>.6)&((best.values[:,0]-best.values[:,1])>.03)&torch.isfinite(best.values[:,1])
    return i[valid],j[valid]


@torch.no_grad()
def compatible_cost(patches_a,patches_b,indices):
    i,j=indices
    if len(i)<8:return 0.,dict(reliable=False,matched_patches=len(i))
    distance=1-(F.normalize(patches_a[i].float(),dim=-1)*F.normalize(patches_b[j].float(),dim=-1)).sum(-1)
    return float(distance.median()),dict(reliable=True,matched_patches=len(i))
