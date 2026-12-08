"""CPU regression of the exact v2 observer hooks through native DA3 output/align."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from addict import Dict
import geoquery_depth_control_v2 as control
import depth_anything_3.api as api
import depth_anything_3.utils.pose_align as alignment
from depth_anything_3.utils.io.output_processor import OutputProcessor

source=Path(control.__file__)
parsed=ast.parse(source.read_text())
gpu=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='extract_depth')
loop=next(n for n in gpu.body if isinstance(n,ast.For))
hooks=[n for n in loop.body if isinstance(n,ast.FunctionDef) and n.name in ('observe_convert','observe_fit','observe_align')]
assert len(hooks)==3
rows=[]
for label,include,value in [('missing',False,None),('Dict',True,Dict()),('None',True,None),('bool_false',True,False),('bool_true',True,True)]:
    # Ten distinct noncollinear cameras also exercise native RANSAC and fit hooks.
    centers=np.random.default_rng(2026).normal(size=(10,3)).astype(np.float32)
    ex=np.repeat(np.eye(4,dtype=np.float32)[None],10,0);ex[:,:3,3]=-centers
    raw_ext=ex.copy();raw_ext[:,:3,3]*=2.7
    k=np.repeat(np.eye(3,dtype=np.float32)[None],10,0)
    raw=Dict(depth=torch.full((1,10,8,8,1),5.4),extrinsics=torch.from_numpy(raw_ext[None]),intrinsics=torch.from_numpy(k[None]))
    if include: raw['is_metric']=value
    captured={};fits=[]
    native_fit=alignment._umeyama_sim3_from_paths;native_align=api.align_poses_umeyama
    env={'native_convert':OutputProcessor(),'captured':captured,'metric_metadata':control.metric_metadata,
         'native_fit':native_fit,'native_align':native_align,'fit_checks':fits,'independent_sim3':control.independent_sim3}
    exec(compile(ast.Module(body=hooks,type_ignores=[]),str(source),'exec'),env)
    alignment._umeyama_sim3_from_paths=env['observe_fit'];api.align_poses_umeyama=env['observe_align']
    try:
        pred=env['observe_convert'](raw)
        result=api.DepthAnything3._align_to_input_extrinsics_intrinsics(None,torch.from_numpy(ex),torch.from_numpy(k),pred,True)
    finally:
        alignment._umeyama_sim3_from_paths=native_fit;api.align_poses_umeyama=native_align
    metadata=captured['is_metric']
    assert metadata['field_present_in_raw_output']==include
    assert metadata['raw_value']==({} if label in ('missing','Dict') else value)
    assert metadata['metric_interpretation']==('DECLARED_BOOLEAN' if label.startswith('bool') else 'UNVERIFIED')
    json.dumps(metadata,allow_nan=False)
    depth_error=float(abs(result.depth-2).max())
    fit_error=max(x['scale_relative_error'] for x in fits)
    assert depth_error<2e-6 and fit_error<1e-5
    rows.append({'case':label,'metadata':metadata,'native_depth_max_error':depth_error,'independent_fit_max_relative_error':fit_error,'native_fit_calls':len(fits)})
control.save(control.OUT/'metadata_cpu_regression.json',{'status':'PASS','cases':rows,'exact_GPU_observer_AST_used':True,
    'source_sha256':control.sha(source),'original_failure':'v1 observer int(AddictDict()) TypeError; no method implementation changed',
    'native_OutputProcessor':{'path':str(Path(api.__file__).parent/'utils/io/output_processor.py'),
       'behavior':'getattr(model_output, is_metric, 0) returns empty addict.Dict when Addict input lacks field'},
    'v1_preserved':True})
print(json.dumps({'status':'PASS','metadata_cases':len(rows),'native_conversion_and_alignment_hooks':3}))
