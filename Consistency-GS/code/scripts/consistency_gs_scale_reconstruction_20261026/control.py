"""Nine independent array elements, four GPUs maximum; resume only safe endpoints."""
import argparse
import shlex
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime,timedelta,timezone
from .common import *

WALL=14400
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}

def command(args):
    return subprocess.run(args,cwd=ROOT,text=True,capture_output=True,check=True,timeout=60).stdout

def submit_report():
    path=RUN/'control/report_submission.json'
    if path.exists():
        rec=read(path);assert rec.get('job_id'),'Ambiguous report submission; do not duplicate'
    else:
        cmd=['/opt/slurm/bin/sbatch','--parsable','--partition=debug','--qos=debug',
             '--ntasks=1','--cpus-per-task=4','--mem=32G','--time=00:29:00','--chdir='+str(ROOT),
             '--job-name=scale30k_report','--output='+str(RUN/'logs/report_%j.out'),
             '--error='+str(RUN/'logs/report_%j.err'),'--wrap',
             'exec '+shlex.join([str(ROOT/'envs/part1/bin/python'),'-B','-m',__package__+'.report'])]
        rec=dict(status='SUBMITTING',command=cmd,utc=utc());write(path,rec)
        job=command(cmd).strip().split(';')[0];assert job.isdigit()
        rec.update(status='SUBMITTED',job_id=job);write(path,rec)
    result=command(['/opt/slurm/bin/sacct','-X','-n','-P','-j',rec['job_id'],'--format=JobID,State,ExitCode'])
    for line in result.splitlines():
        fields=line.split('|')
        if fields[0]!=rec['job_id']:continue
        if fields[1]=='COMPLETED' and fields[2]=='0:0':
            assert read(RUN/'report/verification.json')['status']=='PASS';return True
        if fields[1].split()[0] in TERMINAL:raise RuntimeError('Report failed: '+line)
    return False

def accounting(arrays):
    rows=[]
    for a in arrays:
        if not a.get('job_id'):raise RuntimeError('Unknown previous submission: do not duplicate')
        output=command(['/opt/slurm/bin/sacct','-X','-n','-P','-j',a['job_id'],'--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES'])
        found={}
        for line in output.splitlines():
            fields=line.split('|')
            if len(fields)<5:continue
            for index in a['indices']:
                key=a['job_id']+'_'+str(index)
                if fields[0]==key:found[index]=dict(job_id=key,index=index,state=fields[1].split()[0].rstrip('+'),exit=fields[2],seconds=int(fields[3]),tres=fields[4],attempt=a['attempt'])
        for index in a['indices']:
            row=found.get(index,dict(job_id=a['job_id']+'_'+str(index),index=index,state='ACCOUNTING_PENDING',seconds=0,attempt=a['attempt']))
            row['reserved_seconds']=0 if row['state'] in TERMINAL else WALL
            rows.append(row)
    return rows

def validate_terminal(row):
    ptr=RUN/'control/envelopes'/f"{row['job_id']}.json"
    rec=read(ptr);assert rec['job_id']==row['job_id'] and rec['protocol_sha256']==digest(RUN/'protocol.json')
    if row['state']=='COMPLETED' and row.get('exit')=='0:0':
        assert rec['status']=='COMPLETE';done=read(checked(rec['scientific_receipt']))
        assert done['status']=='PASS' and done['iteration']==30000 and done['clips']==21
        return 'COMPLETE'
    if row.get('exit')=='75:0':
        assert rec['status']=='CHECKPOINTED';checked(rec['checkpoint']);return 'RESUMABLE'
    return 'FAILED'

def submit(indices,attempt,arrays,used):
    assert indices and len(set(indices))==len(indices)
    cap=read(RUN/'protocol.json')['resource']['hard_gpu_seconds']
    assert used+WALL*len(indices)<=cap, 'Hard new-experiment budget; no borrowing W2/W5 ledger'
    verify_freeze();tag='scale30k_'+uuid.uuid4().hex
    wrapper=[str(ROOT/'envs/part1/bin/python'),'-B','-m',__package__+'.element']
    cmd=['/opt/slurm/bin/sbatch','--parsable','--array='+','.join(map(str,indices))+'%8','--job-name=scale30k',
         '--partition=emergency_gpu','--qos=emergency_gpu','--gres=gpu:a800:1','--ntasks=1','--cpus-per-task=4',
         '--mem=128G','--exclude=gpu1-36','--time=04:00:00','--signal=B:USR1@300','--chdir='+str(ROOT),
         '--output='+str(RUN/'logs/%A_%a.out'),'--error='+str(RUN/'logs/%A_%a.err'),
         '--comment='+tag,'--wrap','exec '+shlex.join(wrapper)]
    bj=datetime.now(timezone(timedelta(hours=8)))
    rec=dict(attempt=attempt,indices=indices,command=cmd,status='SUBMITTING',utc=utc(),comment=tag,
        eta=dict(submitted_beijing=bj.isoformat(),queue='UNKNOWN',gpu_hours=[45,60],
                 per_case_compute_hours=[2.5,3.6],wall_hours_with_eight_cards=[6,10],
                 finish_if_resources_immediate=[(bj+timedelta(hours=h)).isoformat() for h in (6,10)],
                 evaluation_minutes_per_case=[3,12],export_minutes=[2,8]))
    arrays.append(rec);write(RUN/'control/jobs.json',arrays)
    out=command(cmd).strip();job=out.split(';')[0];assert job.isdigit(),out
    rec.update(status='SUBMITTED',job_id=job);write(RUN/'control/jobs.json',arrays)
    write(RUN/'control'/f'submission_{attempt}.json',rec)
    print(json.dumps(rec),flush=True)

def monitor():
    import fcntl
    lock=(RUN/'control/controller.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(RUN/'control/controller_process.json',dict(host=socket.gethostname(),pid=os.getpid(),utc=utc()))
    while True:
        verify_freeze();arrays=read(RUN/'control/jobs.json') if (RUN/'control/jobs.json').exists() else []
        if not arrays:submit(list(range(20)),1,arrays,0)
        rows=accounting(arrays);settled=sum(r['seconds'] for r in rows if r['state'] in TERMINAL)
        committed=settled+sum(r['reserved_seconds'] for r in rows);actual=sum(r['seconds'] for r in rows)
        live=any(r['state'] not in TERMINAL for r in rows);last={r['index']:r for r in rows};states={}
        for i,row in last.items():
            try:states[str(i)]=validate_terminal(row) if row['state'] in TERMINAL else row['state']
            except Exception as e:states[str(i)]='RECEIPT_FAILURE: '+repr(e)
        report=dict(utc=utc(),status='RUNNING' if live else 'TERMINAL_CHECK',cases=states,actual_gpu_seconds=actual,
                    settled_gpu_seconds=settled,committed_gpu_seconds=committed,cap=345600,rows=rows)
        write(RUN/'control/status.json',report)
        if not live:
            retry=[int(i) for i,s in states.items() if s=='RESUMABLE']
            bad={i:s for i,s in states.items() if s not in ('COMPLETE','RESUMABLE')}
            if retry:
                # Original arrays have no live elements here: a new %4 array
                # cannot accidentally overlap another four-GPU array.
                if max(a['attempt'] for a in arrays)>=8 or settled+len(retry)*WALL>345600:
                    report['status']='BLOCKED_HARD_LIMIT';write(RUN/'control/status.json',report);return
                submit(retry,max(a['attempt'] for a in arrays)+1,arrays,settled)
            elif bad:
                report.update(status='NEEDS_ATTENTION',errors=bad);write(RUN/'control/status.json',report);return
            elif len(states)==20 and all(v=='COMPLETE' for v in states.values()):
                complete=submit_report()
                report['status']='COMPLETE' if complete else 'REPORT_SUBMITTED'
                write(RUN/'control/status.json',report)
                if complete:return
        time.sleep(120)

def element():
    verify_freeze();index=int(os.environ['SLURM_ARRAY_TASK_ID']);job=os.environ['SLURM_ARRAY_JOB_ID']+'_'+str(index)
    case=read(RUN/'planning/cases.json')[index];task=case['task'];output=RUN/'cases'/task;output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();child=None;requested=[False]
    def signal_child(*args):
        requested[0]=True
        if child is not None and child.poll() is None:child.send_signal(signal.SIGUSR1)
    signal.signal(signal.SIGUSR1,signal_child)
    environment()
    env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    commands=[]
    if case['scene']!='official_room6' and not (output/'independent_p4/complete.json').exists():
        commands.append([str(ROOT/'envs/part1/bin/python'),'-B','-m',__package__+'.p4_probe','--task',task])
    def invoke(cmd,seconds):
        nonlocal child
        remaining=13200-(time.monotonic()-started)
        thisenv=dict(env,CGS_SOFT_SECONDS=str(max(30,remaining)),CGS_HARD_SECONDS=str(max(180,14160-(time.monotonic()-started))))
        child=subprocess.Popen(cmd,cwd=ROOT,env=thisenv)
        try:return child.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:child.wait(timeout=90)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            return 124
    code=0
    for cmd in commands:
        code=invoke(cmd,300)
        if code:break
    while code==0:
        cmd=[str(ROOT/'envs/gsfixer_20261012/bin/python'),'-B','-m',__package__+'.worker','--task',task,'--probe']
        code=invoke(cmd,max(180,14160-(time.monotonic()-started)))
        if code==76:
            assert read(output/'probe_saved.json')['iteration']==7008
            code=0
            if requested[0] or time.monotonic()-started>13020:code=75;break
            continue
        break
    rec=dict(job_id=job,slurm_numeric_job_id=os.environ['SLURM_JOB_ID'],index=index,task=task,code=code,
             protocol_sha256=digest(RUN/'protocol.json'),allocated_elapsed_seconds=time.monotonic()-started,utc=utc())
    if code==0:
        ptr=pointer(output/'complete.json');assert read(ptr['path'])['status']=='PASS';rec.update(status='COMPLETE',scientific_receipt=ptr)
    elif code==75:
        ptr=read(output/'latest_checkpoint.json');checked(ptr);rec.update(status='CHECKPOINTED',checkpoint=ptr)
    else:rec['status']='FAILED'
    write(RUN/'control/envelopes'/f'{job}.json',rec)
    return code

def launch():
    import fcntl
    verify_freeze();lock=(RUN/'control/launch.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (RUN/'launch.json').exists(), 'An existing launch must be inspected, never duplicated'
    with (RUN/'logs/controller.out').open('a') as out,(RUN/'logs/controller.err').open('a') as err:
        cmd=[sys.executable,'-B','-m',__package__+'.control','--monitor']
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=err,start_new_session=True)
    write(RUN/'launch.json',dict(pid=proc.pid,host=socket.gethostname(),command=cmd,utc=utc()))
    print(json.dumps(read(RUN/'launch.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--monitor',action='store_true');p.add_argument('--element',action='store_true');a=p.parse_args()
    try:
        if a.element:raise SystemExit(element())
        elif a.monitor:monitor()
        elif a.launch:launch()
    except Exception as e:
        write(RUN/'control/failures'/f'{socket.gethostname()}_{os.getpid()}.json',dict(error=repr(e),traceback=traceback.format_exc(),utc=utc()));raise
