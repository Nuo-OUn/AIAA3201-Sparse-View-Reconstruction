"""Fixed-camera, no-fit evaluations; scores never feed back into training."""
import math
import time
import numpy as np
import torch
from PIL import Image
from .common import *
from .scene import info
from scripts.gsfixer_reproduction_20261012.runtime.state import rng_state,restore_rng

def camera_probe(manager,plan,output):
    from utils.camera_utils import SampleCamera
    from gaussian_renderer import render
    rows=[]
    if plan['kind']=='p4':
        reference=read(output/'independent_p4/complete.json')
        with torch.no_grad():
            for rec in reference['rows']:
                saved=np.load(checked(rec['result']));cam=SampleCamera(info(rec['camera']))
                prediction=render(cam,manager.scene.gaussians,manager.args.pipe,manager.background,use_trained_exp=False)['render'].cpu().numpy()
                assert np.allclose(cam.world_view_transform.cpu(),saved['world_view'],atol=2e-6,rtol=1e-5)
                assert np.allclose(cam.projection_matrix.cpu(),saved['projection'],atol=2e-6,rtol=1e-5)
                assert np.allclose(prediction,saved['rgb'],atol=2e-6,rtol=1e-5),float(np.max(np.abs(prediction-saved['rgb'])))
                rows.append(dict(image=rec['camera']['image_name'],max_abs=float(np.max(np.abs(prediction-saved['rgb'])))))
    # Analytic pinhole projection versus the actual CUDA camera matrix. Pixel
    # centers are COLMAP .5 boundary coordinates, not array-index centers.
    analytic=[]
    for c in plan['splits']['train_registered']:
        cam=SampleCamera(info(c));w=np.array(c['w2c']);k=np.array(c['K'])
        camera=np.array([[.03,.02,2,1],[-.2,.1,3,1],[.1,-.3,4,1]])
        world=camera@np.linalg.inv(w).T
        clip=world@cam.full_proj_transform.cpu().numpy();ndc=clip[:,:2]/clip[:,3:4]
        pixels=(ndc+1)*np.array([c['width'],c['height']])/2
        reference=camera[:,:3]@k.T;reference=reference[:,:2]/reference[:,2:3]
        error=float(np.max(np.abs(pixels-reference)));assert error<3e-4,error
        analytic.append(error)
    write(output/'camera_gate.json',dict(status='PASS',independent_p4=rows,analytic_pixel_max=max(analytic),
        acceptance='Renderer allclose atol2e-6 rtol1e-5; projection analytic absolute3e-4pixel, predeclared before results',
        scope='Conversion/render equivalence, not proof the estimated KITTI cameras are accurate'))

def evaluate(manager,plan,output,iteration,checkpoint):
    dest=output/'evaluation'/str(iteration)
    if (dest/'complete.json').exists():
        saved=read(dest/'complete.json');assert saved['iteration']==iteration
        return
    from utils.camera_utils import SampleCamera
    from gaussian_renderer import render
    from utils.loss_utils import ssim
    import lpips
    before=rng_state();start=time.monotonic()
    assert (ROOT/'.cache/torch/hub/checkpoints/vgg16-397923af.pth').is_file()
    perceptual=lpips.LPIPS(net='vgg',version='0.1',eval_mode=True,verbose=False).cuda().eval().requires_grad_(False)
    dest.mkdir(parents=True,exist_ok=True);rows=[];means={}
    with torch.no_grad():
        for split,cameras in plan['splits'].items():
            for c in cameras:
                checked(c['rgb']);cam=SampleCamera(info(c))
                pred=render(cam,manager.scene.gaussians,manager.args.pipe,manager.background,use_trained_exp=False)['render'].clamp(0,1)
                gt=torch.from_numpy(np.array(Image.open(c['image_path']).convert('RGB'),copy=True)).permute(2,0,1).cuda().float()/255
                assert pred.shape==gt.shape and torch.isfinite(pred).all()
                mse=float((pred-gt).square().mean());psnr=-10*math.log10(mse)
                row=dict(split=split,image_name=c['image_name'],psnr=psnr,ssim=float(ssim(pred[None],gt[None])),
                         lpips_vgg=float(perceptual(pred[None]*2-1,gt[None]*2-1)),mse=mse,target=c['rgb'])
                assert all(math.isfinite(row[k]) for k in ('psnr','ssim','lpips_vgg'))
                # Independent NumPy PSNR of exactly the same floating point pixels.
                cpu_mse=np.mean((pred.cpu().numpy().astype(np.float64)-gt.cpu().numpy().astype(np.float64))**2)
                row['independent_psnr_delta']=abs(psnr+10*math.log10(cpu_mse));assert row['independent_psnr_delta']<2e-5
                pixels=np.rint(pred.permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                path=dest/split/(Path(c['image_name']).stem+'.png');path.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(pixels).save(path)
                row['render']=pointer(path);rows.append(row)
            subset=[r for r in rows if r['split']==split]
            means[split]={k:float(np.mean([r[k] for r in subset])) for k in ('psnr','ssim','lpips_vgg')}
            means[split]['frames']=len(subset)
    write(dest/'per_frame.json',rows)
    write(dest/'complete.json',dict(status='PASS',iteration=iteration,checkpoint=checkpoint,metrics=means,
          rows=pointer(dest/'per_frame.json'),seconds=time.monotonic()-start,selection='fixed endpoint',
          metric_protocol='float RGB arithmetic per-frame PSNR/native SSIM/LPIPS-VGG; no fitting',
          validation='N/A' if plan['kind']=='native' else 'independent frozen validation',test_used_for_training=False))
    del perceptual;restore_rng(before);torch.cuda.empty_cache()

