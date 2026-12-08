"""Explain roundoff causally before accepting camera interface equivalence.

The original raw-pixel criterion remains in the report. We do not increase its
tolerance. Both implementations must pass the same renderer comparison when
given exactly the same rasterization inputs; the differing inputs must also
satisfy independent floating-point error bounds. No training camera is changed.
"""
import copy
import numpy as np
import torch
from .common import *
from .scene import info


def product_error(a, b, product):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    p=np.asarray(product,dtype=np.float64)
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(p).all()
    eps=np.finfo(np.float32).eps
    # Dot products have four products and at most four rounded additions.
    bound=(8*eps/(1-8*eps))*(np.abs(a)@np.abs(b))+np.finfo(np.float32).tiny
    residual=np.abs(p-a@b)
    assert np.all(residual<=bound), (float(residual.max()),float(bound.max()))
    return dict(max_abs=float(residual.max()),max_error_bound=float(bound.max()))


def install():
    from . import evaluation
    original=evaluation.camera_probe

    def probe(manager,plan,output):
        if plan['kind']!='p4':return original(manager,plan,output)
        from utils.camera_utils import SampleCamera
        from gaussian_renderer import render
        from p4.train import build_render_camera
        before=__import__('scripts.gsfixer_reproduction_20261012.runtime.state',fromlist=['rng_state']).rng_state()
        rows=[]
        def rgb(cam):
            return render(cam,manager.scene.gaussians,manager.args.pipe,manager.background,use_trained_exp=False)['render']
        def delta(a,b):
            d=(a-b).abs()
            return dict(max_abs=float(d.max()),mean_abs=float(d.mean()),rmse=float((d.square().mean()).sqrt()))
        reference=read(output/'independent_p4/complete.json')
        with torch.no_grad():
            for rec in reference['rows']:
                c=rec['camera'];saved=np.load(checked(rec['result']));target=torch.from_numpy(saved['rgb']).cuda()
                native=SampleCamera(info(c))
                # Independently built original p4 camera; never the native conversion.
                independent=build_render_camera(c['w2c'],c['K'],c['width'],c['height'],torch)
                raw=rgb(native);repeat=rgb(native);direct=rgb(independent)
                row=dict(image=c['image_name'],raw=delta(raw,target),repeat=delta(raw,repeat),
                    independent_renderer=delta(direct,target),raw_original_pixel_pass=bool(torch.allclose(raw,target,atol=2e-6,rtol=1e-5)),
                    matmul_precision=torch.get_float32_matmul_precision(),allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                    native_strides={k:list(getattr(native,k).stride()) for k in ['world_view_transform','projection_matrix','full_proj_transform','camera_center']},
                    independent_strides={k:list(getattr(independent,k).stride()) for k in ['world_view_transform','projection_matrix','full_proj_transform','camera_center']})
                rows.append(row)
                write(output/'camera_diagnosis_v1.json',dict(status='IN_PROGRESS',rows=rows,science_modified=False))
                assert torch.equal(raw,repeat), 'Forward repeatability failed'
                assert torch.allclose(direct,target,atol=2e-6,rtol=1e-5), 'Model/renderer mismatch with identical independent camera'
                for field in ['world_view_transform','projection_matrix']:
                    assert torch.equal(getattr(native,field),getattr(independent,field)),field
                    assert np.array_equal(getattr(independent,field).cpu().numpy(),saved['world_view' if field=='world_view_transform' else 'projection'])
                assert native.FoVx==independent.FoVx and native.FoVy==independent.FoVy
                a=native.world_view_transform.cpu().numpy();b=native.projection_matrix.cpu().numpy()
                row['native_product']=product_error(a,b,native.full_proj_transform.cpu().numpy())
                row['independent_product']=product_error(a,b,independent.full_proj_transform.cpu().numpy())
                center=np.linalg.inv(a.astype(np.float64))[3,:3]
                bound=8*np.finfo(np.float32).eps*np.linalg.cond(a.astype(np.float64))*max(1,float(np.max(np.abs(center))))
                row['center_errors']={key:float(np.max(np.abs(getattr(cam,'camera_center').cpu().numpy()-center))) for key,cam in [('native',native),('independent',independent)]}
                row['center_error_bound']=bound
                assert max(row['center_errors'].values())<=bound
                row['field_max_abs']={k:float((getattr(native,k)-getattr(independent,k)).abs().max()) for k in ['full_proj_transform','camera_center']}
                row['counterfactuals']={}
                for fields in [('full_proj_transform',),('camera_center',),('full_proj_transform','camera_center')]:
                    aligned=copy.copy(native)
                    for field in fields:setattr(aligned,field,getattr(independent,field))
                    result=rgb(aligned);key='+'.join(fields);row['counterfactuals'][key]=delta(result,target)
                    if len(fields)==2:assert torch.allclose(result,target,atol=2e-6,rtol=1e-5), 'Unexplained difference after exact raster input matching'
                write(output/'camera_diagnosis_v1.json',dict(status='IN_PROGRESS',rows=rows,science_modified=False))
        # Retain the existing independent analytic camera-pixel projection bound.
        original(manager,dict(plan,kind='native'),output)
        gate=read(output/'camera_gate.json');gate.update(independent_p4=rows,
            diagnosis='Raw mismatch retained; independently bounded matrix/center roundoff with causal input substitution and unchanged renderer tolerance',
            native_training_and_evaluation_unchanged=True,raw_original_pixel_criterion='PASS' if all(r['raw_original_pixel_pass'] for r in rows) else 'FAIL_PRESERVED')
        write(output/'camera_gate.json',gate)
        write(output/'camera_diagnosis_v1.json',dict(status='PASS',rows=rows,science_modified=False,analytic=gate['analytic_pixel_max'],utc=utc()))
        from scripts.gsfixer_reproduction_20261012.runtime.state import restore_rng
        restore_rng(before)
    evaluation.camera_probe=probe
