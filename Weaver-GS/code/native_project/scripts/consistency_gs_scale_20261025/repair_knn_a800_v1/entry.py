"""Select a pinned sm80 extension; validate real points before unchanged 7k training."""
import argparse
import os
from pathlib import Path
import sys
from ..common import ROOT, RUN, read, write, digest, utc, allocated

REPAIR=RUN/'repair_knn_a800_v1'

def activate():
    manifest=read(REPAIR/'overlay_manifest.json');overlay=REPAIR/'overlay'
    assert manifest['architecture']=='8.0' and manifest['source_unchanged'] is True
    assert digest(REPAIR/'source_manifest.json')==manifest['source_manifest_sha256']
    for rel,sha in manifest['files'].items():assert digest(overlay/rel)==sha,rel
    for name,module in list(sys.modules.items()):
        if name=='simple_knn' or name.startswith('simple_knn.'):
            assert Path(module.__file__).resolve().is_relative_to(overlay.resolve()),'Wrong KNN already imported'
    sys.path.insert(0,str(overlay))
    os.environ['PYTHONPATH']=os.pathsep.join(dict.fromkeys([str(overlay),str(ROOT)]+[p for p in os.environ.get('PYTHONPATH','').split(os.pathsep) if p]))
    return manifest

def numerical_gate(scene):
    import torch
    import numpy as np
    from scipy.spatial import cKDTree
    from p4.geometry import read_colmap_text
    from simple_knn._C import distCUDA2
    import simple_knn._C as binary
    assert Path(binary.__file__).resolve().is_relative_to((REPAIR/'overlay').resolve())
    info=read(RUN/'planning/assets.json')['scenes'][scene]
    model=read_colmap_text(Path(info['dataset'])/'sparse/0')
    real=np.stack([p.xyz for _,p in sorted(model.points3D.items())]).astype(np.float32)
    rng=np.random.default_rng(20261025)
    samples=[('synthetic',rng.normal(size=(1024,3)).astype(np.float32)),('real_initial_cloud',real)]
    before=torch.cuda.mem_get_info();checks=[]
    for label,xyz in samples:
        reference=(cKDTree(xyz.astype(np.float64)).query(xyz.astype(np.float64),k=4,workers=1)[0][:,1:]**2).mean(axis=1)
        actual=distCUDA2(torch.as_tensor(xyz,device='cuda')).cpu().numpy();torch.cuda.synchronize()
        assert np.isfinite(actual).all() and (actual>=0).all(),label
        assert np.allclose(actual,reference,rtol=1e-4,atol=1e-7), (label,float(np.max(np.abs(actual-reference))))
        checks.append(dict(input=label,points=len(xyz),max_abs_error=float(np.max(np.abs(actual-reference))),
            rtol=1e-4,atol=1e-7,reference='independent FP64 scipy cKDTree mean of three nearest squared distances'))
    torch.cuda.empty_cache()
    write(REPAIR/'gpu_checks'/f'{scene}_{os.environ["SLURM_JOB_ID"]}.json',dict(status='PASS',utc=utc(),
        job=os.environ['SLURM_JOB_ID'],scene=scene,binary=str(binary.__file__),sha256=digest(binary.__file__),
        checks=checks,gpu=torch.cuda.get_device_name(0),free_memory_before=before[0],total_memory=before[1],
        science_changed=False,original_failure_retained=True))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scene',required=True);args=parser.parse_args()
    allocated();activate()
    # Shared Git and rasterizer overlays remain exactly as previously verified.
    from .. import parent
    parent.configure();numerical_gate(args.scene)
    return parent.run(args.scene)

if __name__=='__main__':raise SystemExit(main())
