"""Four training branches then serial fresh repair and image evaluation; no 3DGS."""
import argparse
import os
import signal
import subprocess
import sys
import time
from .common import *

def child(command,started,log):
    elapsed=time.monotonic()-started
    env=dict(os.environ,TEACHGS_SOFT_SECONDS=str(max(1,float(os.environ['TEACHGS_SOFT_SECONDS'])-elapsed)),
        TEACHGS_HARD_SECONDS=str(max(2,float(os.environ['TEACHGS_HARD_SECONDS'])-elapsed)))
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.with_suffix('.out').open('a') as out,log.with_suffix('.err').open('a') as err:
        p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err)
        old=signal.signal(signal.SIGUSR1,lambda *args:p.send_signal(signal.SIGUSR1))
        code=p.wait();signal.signal(signal.SIGUSR1,old)
    return code

def training(group):
    started=time.monotonic();job=os.environ['SLURM_JOB_ID']
    base=[sys.executable,'-B','-m',__package__+'.training','--group',group]
    if not (RUN/'training'/group/'endpoint_008.json').exists():
        code=child(base+['--limit','8'],started,RUN/'logs'/f'{group}_first8_{job}')
        if code:return code
    # A genuinely fresh process restores all LoRA/Adam/RNG before update 9.
    code=child(base+['--limit','320'],started,RUN/'logs'/f'{group}_train_{job}')
    return code

def generated(lane):
    allocated();seg=Segment(RUN/'lanes/generation'/lane)
    tasks=[r["task"] for r in read(RUN/"planning/inference.json")];done=[]
    if seg.resumed:
        for ptr in seg.state.get('children',[]):checked(ptr)
    for task in tasks:
        path=RUN/'generation'/task
        if (path/'complete.json').exists():
            rec=read(path/'complete.json');assert rec['status']=='PASS'
            for k in ('cache','metrics','video'):checked(rec[k])
            done.append(task);continue
        if not seg.enough(300):
            seg.state=dict(done=done,next=task,children=[]);seg.save(seg.state,'Continue remaining fresh repairs');return 75
        write(seg.folder/'progress.json',dict(done=done,task=task,job=seg.job,utc=utc()))
        code=child([sys.executable,'-B','-m',__package__+'.inference','--task',task],seg.started,RUN/'logs'/f'{task}_{seg.job}')
        if code==75:
            ptr=read(path/'latest.json');checked(ptr)
            seg.state=dict(done=done,next=task,children=[ptr]);seg.save({'done':done,'next':task},'Child sampler state/RNG retained');return 75
        if code:raise RuntimeError(f'{task} failed with {code}; no blind retry')
        assert read(path/'complete.json')['status']=='PASS';done.append(task)
    assert len(done)==48;seg.finish(dict(count=48,tasks=done,lane=lane));return 0


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['train','generate']);p.add_argument('--group',choices=list(GROUPS));a=p.parse_args()
    try:return training(a.group) if a.mode=='train' else generated('serial')
    except BaseException as e:
        write(RUN/'failures'/f"{a.mode}_{a.group}_{os.environ.get('SLURM_JOB_ID')}.json",dict(error=repr(e),utc=utc()));raise

if __name__=='__main__':raise SystemExit(main())
