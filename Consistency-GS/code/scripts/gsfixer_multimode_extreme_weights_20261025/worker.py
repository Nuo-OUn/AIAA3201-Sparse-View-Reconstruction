"""Complete training -> fresh generation -> actual 3DGS, under one bounded DAG."""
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
            seg.state=dict(done=done,next=task,children=[]);seg.save(seg.state,'Continue remaining fresh repairs');return 75
        write(seg.folder/'progress.json',dict(done=done,task=task,job=seg.job,utc=utc()))
        code=child([sys.executable,'-B','-m',__package__+'.inference','--task',task],seg.started,RUN/'logs'/f'{task}_{seg.job}')
        if code==75:
            ptr=read(path/'latest.json');checked(ptr)
            seg.state=dict(done=done,next=task,children=[ptr]);seg.save({'done':done,'next':task},'Child sampler state/RNG retained');return 75
        if code:raise RuntimeError(f'{task} failed with {code}; no blind retry')
        assert read(path/'complete.json')['status']=='PASS';done.append(task)
    assert len(done)==6;seg.finish(dict(count=6,tasks=done,lane=lane));return 0

def prepare_gs():
    import torch
    cases={};original=read(PREVIOUS_GS/'planning/cases.json')
    for row in read(RUN/'planning/inference.json'):
        task=row['task'];receipt=read(RUN/'generation'/task/'complete.json')
        assert receipt['status']=='PASS' and receipt['identity']['task']==row and receipt['steps']==50
        cache=torch.load(checked(receipt['cache']),map_location='cpu',weights_only=False)
        oldtask=task.replace('__'+row['model']+'__','__G0__')
        source=original[oldtask];frames=source['frames']
        assert cache['camera_ids']==[f['camera_id'] for f in frames]
        assert tuple(cache['rgb_uint8'].shape)==(49,480,720,3) and cache['rgb_uint8'].dtype==torch.uint8
        assert source['indices']==sorted(range(1,48),key=lambda i:frames[i]['camera_id'])
        cases[task]={**source,**row,'cache':receipt['cache'],'source_receipt':pointer(RUN/'generation'/task/'complete.json')}
    assert len(cases)==TASK_COUNT
    write(RUN/'planning/cases.json',cases)
    write(RUN/'gs_prepared.json',dict(status='PASS',cases=TASK_COUNT,cases_sha256=digest(RUN/'planning/cases.json'),
        scenes_sha256=digest(RUN/'planning/scenes.json'),common_parent_sampling_and_validation=True,utc=utc()))
    return 0

def reconstruct(lane):
    allocated();seg=Segment(RUN/'lanes/reconstruction'/lane)
    gate=read(RUN/'gs_prepared.json');assert gate['status']=='PASS'
    assert digest(RUN/'planning/cases.json')==gate['cases_sha256']
    assert digest(RUN/'planning/scenes.json')==gate['scenes_sha256']
    tasks=read(RUN/'planning/assignment.json')[lane]['tasks'];done=[]
    if seg.resumed:
        for ptr in seg.state.get('children',[]):checked(ptr)
    for number,task in enumerate(tasks):
        output=RUN/'cases'/task
        if (output/'complete.json').exists():
            rec=read(output/'complete.json');assert rec['status']=='PASS' and rec['updates']==2000
            for p in rec['artifacts']:checked(p)
            done.append(task);continue
        if not seg.enough(240):
            seg.state=dict(done=done,next=task,children=[]);seg.save(seg.state,'Finished GS cases preserved');return 75
        while True:
            command=[str(ROOT/'envs/part1/bin/python'),'-B','-m',__package__+'.worker','--mode','gs_case','--task',task]
            if number==0 and not (output/'latest.json').exists():command+=['--probe']
            write(seg.folder/'progress.json',dict(done=done,task=task,job=seg.job,utc=utc()))
            code=child(command,seg.started,RUN/'logs'/f'gs_{task}_{seg.job}')
            if code==76:
                assert read(output/'probe_saved.json')['updates']==8;checked(read(output/'latest.json'));continue
            if code==75:
                ptr=read(output/'latest.json');checked(ptr)
                seg.state=dict(done=done,next=task,children=[ptr]);seg.save({'done':done,'next':task},'Full Gaussian/Adam/RNG and cursor');return 75
            if code:raise RuntimeError(f'{task} GS failed with {code}')
            assert read(output/'complete.json')['updates']==2000;done.append(task);break
    assert len(done)==6;seg.finish(dict(count=6,tasks=done,lane=lane));return 0

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['train','generate','prepare_gs','gs','gs_case'],required=True)
    p.add_argument('--group',choices=list(WEIGHTS));p.add_argument('--lane',choices=[str(i) for i in range(LANE_COUNT)]);p.add_argument('--task');p.add_argument('--probe',action='store_true');a=p.parse_args()
    try:
        if a.mode=='train':return training(a.group)
        if a.mode=='generate':return generated(a.lane)
        if a.mode=='prepare_gs':return prepare_gs()
        if a.mode=='gs':return reconstruct(a.lane)
        # Keep the already-validated p4 training implementation unchanged.
        # A fresh process prevents GSFixer and p4's top-level utils imports mixing.
        from scripts.gsfixer_multimode_reconstruction_20261023 import worker as gs
        gs.RUN=RUN
        return gs.run_case(a.task,a.probe)
    except BaseException as e:
        write(RUN/'failures'/f"{a.mode}_{a.group or a.lane or a.task}_{os.environ.get('SLURM_JOB_ID')}.json",dict(error=repr(e),utc=utc()))
        raise

if __name__=='__main__':raise SystemExit(main())
