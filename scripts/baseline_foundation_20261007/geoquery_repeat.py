"""Characterize native repeated inference without altering prior thresholds."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import geoquery_checks as base
OUT = ROOT / "runs/baseline_foundation_20261007/geoquery/repeat_v1"


def prepare():
    OUT.mkdir(parents=True,exist_ok=False)
    base.save(OUT/'criteria.json',{'purpose':'Locate previous exact-output failure by same-native repeats and exact captured sample/forward inputs; no old verdict or tolerance changes',
        'transport_gate':'project and direct native sample forward inputs/prompt/geometry tensors exactly identical; no image tolerance used for this gate',
        'repeat_outputs':'three native repeated calls per scene; descriptive delta only, never relabel prior output gate PASS',
        'source_sha256':{'p4/part3/views.py':base.sha(ROOT/'p4/part3/views.py'),'vendor/geoquery/src/model.py':base.sha(ROOT/'vendor/geoquery/src/model.py')},
        'old_criteria_sha256':base.sha(ROOT/'runs/baseline_foundation_20261007/geoquery/criteria.json')})
    print(str(OUT))


def gpu():
    import numpy as np
    from PIL import Image
    import torch
    import p4.part3.views as views
    from p4.part3 import config
    if not torch.cuda.is_available() or not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm GPU required')
    criteria=base.read(OUT/'criteria.json')
    for p,h in criteria['source_sha256'].items():
        if base.sha(ROOT/p)!=h:raise ValueError('frozen source changed')
    started=time.perf_counter();cfg=config();assets,_=views.verify_assets();geo=views.load_geoquery(cfg,assets)
    original_forward=geo.forward;original_loader=views.load_geoquery; captured=[];sample_args={}
    def cpu(v):
        if torch.is_tensor(v):return v.detach().cpu().clone()
        if isinstance(v,dict):return {k:cpu(x) for k,x in v.items()}
        return v
    def observed_forward(x,*args,**kwargs):
        captured.append({'x':cpu(x),'prompt':kwargs.get('prompt'),'geometry_inputs':cpu(kwargs.get('geometry_inputs'))})
        return original_forward(x,*args,**kwargs)
    geo.forward=observed_forward
    class Proxy:
        def sample(self,**kwargs):
            sample_args.clear();sample_args.update(copy.deepcopy(kwargs))
            return geo.sample(**kwargs)
    views.load_geoquery=lambda *args,**kwargs:Proxy()
    rows=[]
    try:
        for scene in base.SCENES:
            fixed=ROOT/'runs/baseline_foundation_20261007/geoquery/gpu_v1'/scene/'fixed_inputs'
            folder=OUT/scene;folder.mkdir();captured.clear()
            result=views.generate_round(SimpleNamespace(rendered=str(fixed),output=str(folder/'project'),branch='C1',round=1,seed=2026,max_seconds=600),cfg)
            outputs=[np.asarray(Image.open(folder/'project'/result['views'][0]['rgb']),dtype=np.int16)]
            for repeat in range(3):
                base.seed_all(torch,12026)
                picture,_=geo.sample(**copy.deepcopy(sample_args));picture.save(folder/f'native_repeat_{repeat}.png')
                outputs.append(np.asarray(picture,dtype=np.int16))
            def compare(a,b):
                if torch.is_tensor(a):return bool(torch.equal(a,b))
                if isinstance(a,dict):return a.keys()==b.keys() and all(compare(v,b[k]) for k,v in a.items())
                return a==b
            forward_exact=[compare(captured[0],v) for v in captured[1:]]
            pairs=[]
            for i in range(4):
                for j in range(i+1,4):
                    d=np.abs(outputs[i]-outputs[j]);pairs.append({'left':i,'right':j,'max_uint8':int(d.max()),'mean_uint8':float(d.mean()),'different_channels_fraction':float((d>0).mean())})
            rows.append({'scene':scene,'forward_inputs_exact':forward_exact,'captured_call_count':len(captured),'output_order':['actual_project','native_repeat0','native_repeat1','native_repeat2'],'pairwise_output_deltas':pairs,
                         'forward_tensor_shapes':{'x':list(captured[0]['x'].shape),**{k:list(v.shape) for k,v in captured[0]['geometry_inputs'].items()}},
                         'native_nonidentical_with_exact_same_inputs':any(p['max_uint8']>0 for p in pairs if p['left']>0)})
    finally:
        geo.forward=original_forward;views.load_geoquery=original_loader
    passed=all(all(x['forward_inputs_exact']) for x in rows)
    base.save(OUT/'summary.json',{'transport_status':'PASS' if passed else 'FAIL','original_output_gate':'FAIL_RETAINED','valid_scope':'Exact inference argument/tensor transport; native numerical repeatability separately reported, no official benchmark claim',
                                'rows':rows,'seconds':time.perf_counter()-started,'slurm_job_id':os.environ['SLURM_JOB_ID'],'criteria_sha256':base.sha(OUT/'criteria.json')})
    print(json.dumps({'transport_status':'PASS' if passed else 'FAIL','seconds':time.perf_counter()-started}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('prepare','gpu'),required=True);a=p.parse_args()
    prepare() if a.mode=='prepare' else gpu()
