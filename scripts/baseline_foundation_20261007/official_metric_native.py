"""Run pinned native metrics.py with its unchanged default numeric settings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'
OUT=BASE/'official_native_metrics'
VENDOR=ROOT/'vendor/gaussian-splatting'


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj):
    with path.open('x') as stream:json.dump(obj,stream,indent=2)


def prepare():
    import torch
    import lpips
    OUT.mkdir(exist_ok=False)
    source=Path(lpips.__file__).parent/'weights/v0.1/vgg.pth'
    dest=Path(torch.hub.get_dir())/'checkpoints/vgg.pth'
    if dest.exists():
        if sha(dest)!=sha(source):raise ValueError('Existing linear weight cache differs')
    else:
        shutil.copyfile(source,dest)
    for folder in ['renders','gt']:
        p=OUT/'model/test/ours_30000'/folder;p.parent.mkdir(parents=True,exist_ok=True)
        p.symlink_to(BASE/'official_metric_sample'/folder,target_is_directory=True)
    inherited=read(BASE/'official_metric_sample/criteria.json')
    save(OUT/'criteria.json',dict(scope='Exact native metrics CLI, same two authors images; numeric default configuration probe only',
         thresholds=inherited['thresholds'],names=inherited['names'],expected=inherited['expected'],
         native_metrics_sha256=sha(VENDOR/'metrics.py'),linear_weights_sha256=sha(dest),linear_weights_path=str(dest),
         parent_criteria_sha256=sha(BASE/'official_metric_sample/criteria.json'),
         native_precision_defaults=dict(cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32),
         declared_before_execution=True,original_controlled_fp32_result_preserved=True))
    print('PREPARED native defaults probe; GPU not executed')


def gpu():
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('Allocated GPU required')
    c=read(OUT/'criteria.json')
    if sha(VENDOR/'metrics.py')!=c['native_metrics_sha256'] or sha(Path(c['linear_weights_path']))!=c['linear_weights_sha256']:
        raise ValueError('Frozen source/cache changed')
    if not (Path(torch.hub.get_dir())/'checkpoints/vgg16-397923af.pth').is_file():raise FileNotFoundError('Backbone cache required')
    for row in read(BASE/'official_metric_sample/input_receipts.json')['files']:
        if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Frozen pixels changed')
    if (OUT/'model/results.json').exists():raise FileExistsError('Do not overwrite native evidence')
    sys.path.insert(0,str(VENDOR));sys.argv=[str(VENDOR/'metrics.py'),'-m',str(OUT/'model')]
    runpy.run_path(sys.argv[0],run_name='__main__')
    if any(n=='p4' or n.startswith('p4.') for n in sys.modules):raise RuntimeError('Native reference imported project')
    actual=read(OUT/'model/per_view.json')['ours_30000'];rows=[]
    for name in c['names']:
        for metric in ['PSNR','SSIM','LPIPS']:
            a,e=actual[metric][name],c['expected'][name][metric]
            t=c['thresholds']['psnr_db_absolute'] if metric=='PSNR' else c['thresholds']['ssim_absolute'] if metric=='SSIM' else c['thresholds']['lpips_absolute_floor']+c['thresholds']['lpips_relative']*abs(a)
            rows.append(dict(name=name,metric=metric,actual=a,published=e,delta=a-e,tolerance=t,passed=abs(a-e)<=t))
    save(OUT/'comparison.json',dict(status='PASS' if all(x['passed'] for x in rows) else 'UNVERIFIED',rows=rows,
         scope=c['scope'],training_reproduction='UNVERIFIED',native_imported_project=False,
         precision_defaults=c['native_precision_defaults'],criteria_sha256=sha(OUT/'criteria.json')))
    print(json.dumps(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['prepare','gpu'],required=True)
    if p.parse_args().mode=='prepare':prepare()
    else:gpu()
