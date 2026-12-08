"""Bounded full-chain GPU lanes; child processes isolate p4 from GSFixer imports."""
import argparse,os,signal,subprocess,sys,time
from .common import *

def child(command,started,log):
    elapsed=time.monotonic()-started
    env=dict(os.environ,TEACHGS_SOFT_SECONDS=str(max(1,float(os.environ['TEACHGS_SOFT_SECONDS'])-elapsed)),
        TEACHGS_HARD_SECONDS=str(max(2,float(os.environ['TEACHGS_HARD_SECONDS'])-elapsed)))
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.with_suffix('.out').open('a') as out,log.with_suffix('.err').open('a') as err:
        p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err)
        old=signal.signal(signal.SIGUSR1,lambda *args:p.send_signal(signal.SIGUSR1) if p.poll() is None else None)
        code=p.wait();signal.signal(signal.SIGUSR1,old)
    return code

def training(group):
    started=time.monotonic();job=os.environ['SLURM_JOB_ID']
    base=[sys.executable,'-B','-m',__package__+'.training','--group',group]
    if not (RUN/'training'/group/'endpoint_008.json').exists():
        code=child(base+['--limit','8'],started,RUN/'logs'/f'{group}_first8_{job}')
        if code:return code
    return child(base+['--limit',str(updates())],started,RUN/'logs'/f'{group}_train_{job}')

def prepare(lane):
    allocated();seg=Segment(RUN/'lanes/preparation'/lane)
    if seg.resumed:
        for ptr in seg.state.get('children',[]):checked(ptr)
    scenes=read(RUN/'planning/preparation_assignment.json')[lane]
    for scene in scenes:
        for step,relative in [('parent','parents'),('render','render_progress'),('conditions','preparation')]:
            output=RUN/relative/scene
            if (output/'complete.json').exists():
                assert read(output/'complete.json')['status']=='PASS';continue
            if not seg.enough(300):
                seg.state=dict(scene=scene,step=step,children=[]);seg.save(seg.state,'Continue unfinished preparation stage');return 75
            command=[str(ROOT/'envs/part1/bin/python' if step!='conditions' else ROOT/'envs/gsfixer_20261012/bin/python'),'-B','-m',
                __package__+('.parent' if step=='parent' else '.data_gpu'),'--scene',scene]
            if step!='parent':command+=['--mode',step]
            code=child(command,seg.started,RUN/'logs'/f'prepare_{scene}_{step}_{seg.job}')
            if code==75:
                ptr=read(output/'latest.json');checked(ptr)
                seg.state=dict(scene=scene,step=step,children=[ptr]);seg.save(seg.state,'Child complete checkpoint retained');return 75
            if code:raise RuntimeError(f'{scene}/{step} failed {code}; preserve evidence, no blind retry')
            assert read(output/'complete.json')['status']=='PASS'
    seg.finish(dict(scenes=scenes,count=len(scenes)));return 0

def generated(lane):
    allocated();seg=Segment(RUN/'lanes/generation'/lane)
    tasks=read(RUN/'planning/assignment.json')[lane]['tasks'];done=[]
    if seg.resumed:
        for ptr in seg.state.get('children',[]):checked(ptr)
    for task in tasks:
        path=RUN/'generation'/task
        if (path/'complete.json').exists():
            rec=read(path/'complete.json');assert rec['status']=='PASS'
            for k in ('cache','metrics','video'):checked(rec[k])
            done.append(task);continue
        if not seg.enough(300):
            seg.state=dict(done=done,next=task,children=[]);seg.save(seg.state,'Continue remaining repairs');return 75
        write(seg.folder/'progress.json',dict(done=done,task=task,job=seg.job,utc=utc()))
        code=child([sys.executable,'-B','-m',__package__+'.inference','--task',task],seg.started,RUN/'logs'/f'{task}_{seg.job}')
        if code==75:
            ptr=read(path/'latest.json');checked(ptr)
            seg.state=dict(done=done,next=task,children=[ptr]);seg.save(seg.state,'Full sampler/RNG retained');return 75
        if code:raise RuntimeError(f'{task} failed {code}; no blind retry')
        assert read(path/'complete.json')['status']=='PASS';done.append(task)
    assert len(done)==len(tasks);seg.finish(dict(count=len(done),tasks=done,lane=lane));return 0

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['train','prepare','generate'],required=True)
    p.add_argument('--group',choices=list(WEIGHTS));p.add_argument('--lane',choices=[str(i) for i in range(8)]);a=p.parse_args()
    try:return training(a.group) if a.mode=='train' else prepare(a.lane) if a.mode=='prepare' else generated(a.lane)
    except BaseException as e:
        write(RUN/'failures'/f'{a.mode}_{a.group or a.lane}_{os.environ.get("SLURM_JOB_ID")}.json',dict(error=repr(e),utc=utc()));raise

if __name__=='__main__':raise SystemExit(main())
