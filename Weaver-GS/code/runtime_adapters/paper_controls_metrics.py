"""Official metric pass in the same finite successful GPU allocation."""
import os,time,gc,statistics
from pathlib import Path
from scale399_qss import read,checked,pointer,atomic_json
from gsfixer_public_metric.metric import Metrics,PROTOCOL

def compute(spec,contract_ptr,variant,metric_cache):
    import torch
    gc.collect();torch.cuda.empty_cache()
    out=Path(spec['output']);native=out/'native/cases'/(spec['scene']+'__'+spec['group'])
    done=read(native/'evaluation/30000/complete.json')
    assert done['status']=='PASS' and done['iteration']==30000 and done['test_used_for_training'] is False
    contract=read(checked(contract_ptr));expected={(r['split'],r['image_name']):r for r in contract['cameras']}
    metric=Metrics(device='cuda',threads=4,cache=metric_cache)
    per=[];seen=set();begin=time.time()
    for row in read(checked(done['rows'])):
        if row['split']=='train_registered':continue
        k=row['split'],row['image_name'];assert k in expected and k not in seen;seen.add(k)
        camera=expected[k];assert row['target']==camera['target']
        values=metric(checked(row['render']),checked(row['target']))
        per.append(dict(values,camera_id=camera['camera_id'],split=row['split'],pred=row['render'],target=row['target']))
    assert seen==set(expected) and per
    rows=out/'official_metrics_per_image.json';atomic_json(rows,per)
    atomic_json(out/'official_metrics.json',dict(status='COMPUTED_WAITING_SLURM_0_0',variant=variant,task_id=spec['task_id'],
        job_id=os.environ['SLURM_JOB_ID'],protocol=PROTOCOL,images=len(per),rows=pointer(rows),contract=contract_ptr,
        metrics={m:statistics.mean(r[m] for r in per) for m in ('psnr','ssim','lpips')},seconds=time.time()-begin))
