"""Retain failed supplement; normalize only NumPy scalar pickle types in new native checkpoints."""
import argparse
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

sys.dont_write_bytecode=True
SOURCE=Path(__file__).with_name('gs_supplement.py')
spec=importlib.util.spec_from_file_location('frozen_gs_supplement',SOURCE)
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
FAILED=s.OUT
s.OUT=FAILED.parent/'gs_supplement_retry';s.m.BASE=s.OUT


def normalize(value,path='',changes=None):
    if isinstance(value,np.generic):
        if changes is not None:changes.append(dict(path=path,original_type=str(type(value)),value=value.item()))
        return value.item()
    if isinstance(value,dict):return {k:normalize(v,path+'/'+str(k),changes) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(normalize(v,path+'/'+str(i),changes) for i,v in enumerate(value))
    return value


def prepare():
    import torch
    s.prepare()
    path=FAILED/'saved_native_a/native_checkpoint.pth'
    original=torch.load(path,map_location='cpu',weights_only=False)
    changes=[];normalized=normalize(original,changes=changes)
    buffer=io.BytesIO();torch.save(normalized,buffer);buffer.seek(0)
    loaded=torch.load(buffer,map_location='cpu',weights_only=True)
    result=s.m.tensor_compare(normalized,loaded,0,0,torch)
    if not result['passed']:raise ValueError('Exact normalized CPU native checkpoint round-trip failed')
    s.m.write(s.OUT/'loader_preflight.json',dict(status='PASS',wrapper_sha256=s.m.sha(__file__),original_supplement_sha256=s.m.sha(SOURCE),
             failed_native_checkpoint_sha256=s.m.sha(path),normalization=changes,roundtrip=result,
             criteria_unchanged=True,epsilon_unchanged=True,tensor_values_unchanged=True,
             repair='new native checkpoint numpy scalar pickle types -> numerically identical Python scalar types only'))
    print('CPU weights_only=True native checkpoint load PASS; normalized',changes)


def worker(args):
    import torch
    proof=s.m.read(s.OUT/'loader_preflight.json')
    if proof['wrapper_sha256']!=s.m.sha(__file__) or proof['original_supplement_sha256']!=s.m.sha(SOURCE):raise ValueError('Frozen compatibility wrapper changed')
    original_save=torch.save
    def save(value,path,*a,**kw):
        if isinstance(path,(str,Path)) and Path(path).name=='native_checkpoint.pth':value=normalize(value)
        return original_save(value,path,*a,**kw)
    torch.save=save
    try:s.worker(args)
    finally:torch.save=original_save


def run():
    started=time.monotonic()
    for variant in ('saved','anisotropic'):
        for arm in ('native_a','native_b','project'):
            folder=s.OUT/f'{variant}_{arm}';folder.mkdir()
            command=[sys.executable,'-B',str(Path(__file__).resolve()),'--mode','worker','--variant',variant,'--arm',arm]
            with (folder/'process.log').open('x') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,270-(time.monotonic()-started)))
    s.compare()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['prepare','worker','gpu','compare'],required=True)
    p.add_argument('--variant',choices=['saved','anisotropic']);p.add_argument('--arm',choices=['native_a','native_b','project']);a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='worker':worker(a)
    elif a.mode=='gpu':run()
    else:s.compare()


if __name__=='__main__':main()
