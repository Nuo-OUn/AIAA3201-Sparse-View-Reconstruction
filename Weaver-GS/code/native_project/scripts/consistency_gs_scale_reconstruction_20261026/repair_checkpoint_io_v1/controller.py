"""Wait for the original array to finish, then resume only the audited failed case."""
import fcntl
import shlex
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone
from .. import control as old
from .common import *


def repair_authorized(row, audit):
    return (row['job_id'] == '13343252_7' and row['index'] == 7
            and row['state'] == 'FAILED' and row.get('exit') == '1:0'
            and read(checked(audit['envelope']))['status'] == 'FAILED')


def submit(indices, attempt, arrays, settled):
    assert indices and len(indices) == len(set(indices))
    assert settled + old.WALL * len(indices) <= read(RUN/'protocol.json')['resource']['hard_gpu_seconds']
    verify_repair()
    tag = 'scale30k_io_' + uuid.uuid4().hex
    cmd = ['/opt/slurm/bin/sbatch', '--parsable', '--array='+','.join(map(str,indices))+'%8',
           '--job-name=scale30k_io', '--partition=emergency_gpu', '--qos=emergency_gpu',
           '--gres=gpu:a800:1', '--ntasks=1', '--cpus-per-task=4', '--mem=128G',
           '--exclude=gpu1-36', '--time=04:00:00', '--signal=B:USR1@300', '--chdir='+str(ROOT),
           '--output='+str(RUN/'logs/%A_%a.out'), '--error='+str(RUN/'logs/%A_%a.err'),
           '--comment='+tag, '--wrap', 'exec '+shlex.join([str(ROOT/'envs/part1/bin/python'),
           '-B','-m',__package__+'.element'])]
    now = datetime.now(timezone(timedelta(hours=8)))
    rec = dict(status='SUBMITTING', attempt=attempt, indices=indices, command=cmd, utc=utc(), comment=tag,
               recovery='verified_checkpoint_io_v1', eta=dict(submitted_beijing=now.isoformat(),
               queue='UNKNOWN', resumed_case7_compute_minutes=[40,75], evaluation_minutes=[3,12],
               export_minutes=[2,8], finish_if_immediate_case7=[(now+timedelta(minutes=m)).isoformat() for m in (45,95)],
               scope='Case7 resumes21000 with14clips retained; other safe75 cases use their actual checkpoints'))
    arrays.append(rec); write(RUN/'control/jobs.json', arrays)
    job = old.command(cmd).strip().split(';')[0]; assert job.isdigit()
    rec.update(status='SUBMITTED',job_id=job);write(RUN/'control/jobs.json',arrays)
    write(RUN/'control'/('submission_%d.json'%attempt),rec)
    print(json.dumps(rec),flush=True)


def monitor():
    verify_repair()
    # The immutable audit authorizes only this failed attempt, never other errors.
    auth = read(REPAIR/'authorization.json'); audit = read(checked(auth['audit']))
    assert audit['status']=='PASS' and audit['iteration']==21000
    lock=(RUN/'control/controller.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(RUN/'control/controller_process.json',dict(pid=os.getpid(),host=socket.gethostname(),utc=utc(),entry=__package__+'.controller'))
    while True:
        verify_repair(); arrays=read(RUN/'control/jobs.json'); rows=old.accounting(arrays)
        settled=sum(r['seconds'] for r in rows if r['state'] in old.TERMINAL)
        committed=settled+sum(r['reserved_seconds'] for r in rows)
        last={r['index']:r for r in rows}; states={}; live=any(r['state'] not in old.TERMINAL for r in rows)
        for index,row in last.items():
            try:
                value=old.validate_terminal(row) if row['state'] in old.TERMINAL else row['state']
                if value=='FAILED' and repair_authorized(row,audit):
                    assert read(RUN/'cases'/audit['task']/'latest_checkpoint.json')==audit['checkpoint']
                    value='REPAIR_AUTHORIZED'
                states[str(index)]=value
            except Exception as error: states[str(index)]='RECEIPT_FAILURE: '+repr(error)
        report=dict(utc=utc(),status='RUNNING' if live else 'TERMINAL_CHECK',cases=states,
                    actual_gpu_seconds=sum(r['seconds'] for r in rows),settled_gpu_seconds=settled,
                    committed_gpu_seconds=committed,cap=345600,rows=rows,repair_authorization=auth)
        write(RUN/'control/status.json',report)
        if not live:
            retry=[int(i) for i,s in states.items() if s in ('RESUMABLE','REPAIR_AUTHORIZED')]
            bad={i:s for i,s in states.items() if s not in ('COMPLETE','RESUMABLE','REPAIR_AUTHORIZED')}
            if retry:
                if max(a['attempt'] for a in arrays)>=8 or settled+len(retry)*old.WALL>345600:
                    report['status']='BLOCKED_HARD_LIMIT';write(RUN/'control/status.json',report);return
                submit(retry,max(a['attempt'] for a in arrays)+1,arrays,settled)
            elif bad:
                report.update(status='NEEDS_ATTENTION',errors=bad);write(RUN/'control/status.json',report);return
            elif len(states)==20 and all(s=='COMPLETE' for s in states.values()):
                done=old.submit_report();report['status']='COMPLETE' if done else 'REPORT_SUBMITTED'
                write(RUN/'control/status.json',report)
                if done:return
        time.sleep(120)


if __name__=='__main__':
    monitor()
