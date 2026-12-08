"""One CPU helper; switches only the idle scheduler after a real CPU audit succeeds."""
import fcntl
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from .common import *


def main():
    assert socket.gethostname().split('.')[0]=='mgmt-6', 'Owner host required'
    verify_repair()
    for relative,sha in read(REPAIR/'helper_freeze.json')['files'].items():
        assert digest(ROOT/relative)==sha,relative
    lock=(REPAIR/'activation_helper.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(REPAIR/'helper_process.json',dict(pid=os.getpid(),host=socket.gethostname(),utc=utc()))
    deadline=time.monotonic()+72*3600
    job=read(REPAIR/'audit_cpu_submission.json')['job_id']
    while time.monotonic()<deadline:
        result=subprocess.run(['/opt/slurm/bin/sacct','-X','-n','-P','-j',job,
                               '--format=JobID,State,ExitCode,ElapsedRaw'],capture_output=True,text=True,check=True)
        row=next((s.split('|') for s in result.stdout.splitlines() if s.split('|')[0]==job),None)
        if row and row[1]=='COMPLETED' and row[2]=='0:0':break
        if row and row[1].split()[0] in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'):
            raise RuntimeError('CPU checkpoint audit did not pass: '+str(row))
        write(REPAIR/'helper_status.json',dict(status='WAITING_FOR_ACTUAL_CPU_AUDIT',job_id=job,utc=utc()))
        time.sleep(60)
    else:raise TimeoutError('CPU audit wait exceeded72h')
    audit=read(REPAIR/'checkpoint_audit.json')
    assert audit['status']=='PASS' and audit['job_id']==job and audit['iteration']==21000
    assert read(RUN/'cases'/audit['task']/'latest_checkpoint.json')==audit['checkpoint']
    assert not (REPAIR/'launch.json').exists(), 'Already activated; never duplicate'
    process=read(RUN/'control/controller_process.json')
    assert process['host']=='mgmt-6' and process['pid']==2016448, 'Unexpected owner'
    pid=process['pid']; stopped=False
    while Path('/proc/%d'%pid).exists():
        cmd=Path('/proc/%d/cmdline'%pid).read_bytes().replace(b'\x00',b' ').decode()
        assert '-m scripts.consistency_gs_scale_reconstruction_20261026.control --monitor' in cmd
        wchan=Path('/proc/%d/wchan'%pid).read_text()
        if 'hrtimer' not in wchan and 'hrtime' not in wchan:
            time.sleep(5);continue
        os.kill(pid,signal.SIGSTOP);stopped=True
        try:
            children=Path('/proc/%d/task/%d/children'%(pid,pid)).read_text().strip()
            jobs=read(RUN/'control/jobs.json')
            if children or any(a.get('status')!='SUBMITTED' or not a.get('job_id') for a in jobs):
                os.kill(pid,signal.SIGCONT);stopped=False;time.sleep(5);continue
            # Freeze administrative evidence before replacing only this CPU process.
            for relative in ('control/jobs.json','control/status.json','control/controller_process.json'):
                dest=REPAIR/'activation_snapshot'/relative
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open('xb') as f:f.write((RUN/relative).read_bytes())
            os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);stopped=False
            break
        finally:
            if stopped:os.kill(pid,signal.SIGCONT)
    until=time.monotonic()+20
    while Path('/proc/%d'%pid).exists() and time.monotonic()<until:time.sleep(.2)
    assert not Path('/proc/%d'%pid).exists(), 'Previous owner has not exited'
    with (RUN/'control/controller.lock').open('r') as owner_lock:
        fcntl.flock(owner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(owner_lock,fcntl.LOCK_UN)
    write(REPAIR/'authorization.json',dict(status='AUTHORIZED_CHECKPOINT_RECOVERY',audit=pointer(REPAIR/'checkpoint_audit.json'),
          audit_slurm=row,failed_attempt='13343252_7',failed_gpu_seconds=5314,
          old_failure_retained=True,old_owner_exited=pid,owner_lock_free=True,gpu_signals=0,utc=utc(),
          resume_only_after_original_array_terminal=True,scientific_protocol_unchanged=True))
    cmd=[str(ROOT/'envs/part1/bin/python'),'-B','-m',__package__+'.controller']
    with (REPAIR/'controller.out').open('ab') as out,(REPAIR/'controller.err').open('ab') as err:
        child=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=err,start_new_session=True)
    write(REPAIR/'launch.json',dict(pid=child.pid,host=socket.gethostname(),command=cmd,utc=utc(),gpu_signals=0))
    write(RUN/'active_manifest.json',dict(entry=__package__+'.controller',planning='planning/cases.json',
          execution_repair='repair_checkpoint_io_v1',original_protocol_sha256=digest(RUN/'protocol.json'),utc=utc()))
    write(REPAIR/'helper_status.json',dict(status='ACTIVATED',controller_pid=child.pid,utc=utc()))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write(REPAIR/'activation_failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=utc()))
        raise
