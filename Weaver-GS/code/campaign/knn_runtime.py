"""Activate unchanged-source A800 KNN and check actual scene initialization."""
from common import *
import sys
def activate():
    meta=read(RUN/'runtime/simple_knn_sm80/complete.json');assert meta['status']=='PASS' and meta['source_unchanged'] and meta['architecture']=='8.0'
    source=Path(meta['source_directory']);overlay=Path(meta['overlay'])
    for n,d in meta['source_hashes'].items():assert sha(source/n)==d
    for n,d in meta['files'].items():assert sha(overlay/n)==d
    sys.path.insert(0,str(overlay));os.environ['PYTHONPATH']=str(overlay)+os.pathsep+os.environ.get('PYTHONPATH','')
    return meta
def verify_points(scene):
    import numpy as np,torch
    meta=activate();from simple_knn import _C
    assert Path(_C.__file__).resolve().is_relative_to(Path(meta['overlay']).resolve())
    assert torch.cuda.get_device_capability(0)==(8,0)
    from p4.geometry import read_colmap_text
    asset=read(RUN/'samples/planning/assets.json')['scenes'][scene]
    model=read_colmap_text(Path(asset['dataset'])/'sparse/0');points=np.asarray([p.xyz for p in model.points3D.values()],dtype=np.float32)
    indices=np.unique(np.rint(np.linspace(0,len(points)-1,32)).astype(int));expected=[]
    for i in indices:
        dist=np.sum((points-points[i])**2,axis=1);dist[i]=np.inf;expected.append(np.partition(dist,3)[:3].mean())
    result=_C.distCUDA2(torch.from_numpy(points).cuda());torch.cuda.synchronize()
    assert result.shape==(len(points),) and torch.isfinite(result).all() and torch.all(result>=0)
    got=result[torch.from_numpy(indices).cuda()].cpu().numpy();np.testing.assert_allclose(got,np.asarray(expected),rtol=2e-4,atol=1e-6)
    out=RUN/'runtime/knn_gpu_checks'/scene/(os.environ['SLURM_JOB_ID']+'.json')
    write(out,dict(status='PASS',points=len(points),sampled_queries=len(indices),check='Exact three-neighbor mean squared distance against CPU brute-force on the same initial point cloud',
        max_absolute_error=float(np.max(np.abs(got-expected))),binary_sha256=sha(_C.__file__),job=os.environ['SLURM_JOB_ID'],optimizer_updates=0))
