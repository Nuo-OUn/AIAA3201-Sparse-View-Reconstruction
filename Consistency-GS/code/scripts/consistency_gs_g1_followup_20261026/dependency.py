"""Durable completion barrier; held jobs consume no GPU while predecessors run.

Do not bind an afterok to an array that may exit safely and be continued under
another ID. Bind the eventual report, all actual attempts and scientific receipts.
"""
import os
import socket
import subprocess
from .common import *

def predecessor_evidence():
    status=read(PREDECESSOR/'control/status.json')
    if status.get('status')!='COMPLETE':return None
    assert len(status['cases'])==20 and set(status['cases'].values())=={'COMPLETE'}
    verification=read(PREDECESSOR/'report/verification.json')
    assert verification['status']=='PASS' and verification['cases']==20
    assert verification['generated_clips']==420 and verification['evaluations']==80
    from scripts.consistency_gs_scale_reconstruction_20261026 import control as old
    arrays=read(PREDECESSOR/'control/jobs.json');rows=old.accounting(arrays)
    if any(r['state'] not in old.TERMINAL for r in rows):return None
    latest={r['index']:r for r in rows}
    assert len(latest)==20 and all(old.validate_terminal(r)=='COMPLETE' for r in latest.values())
    report=read(PREDECESSOR/'control/report_submission.json')
    text=old.command(['/opt/slurm/bin/sacct','-X','-n','-P','-j',report['job_id'],'--format=JobID,State,ExitCode'])
    assert any(line.split('|')[:3]==[report['job_id'],'COMPLETED','0:0'] for line in text.splitlines())
    live=old.command(['/opt/slurm/bin/squeue','--array','-u','HPC_USER','-h','-o','%i'])
    ids={r['job_id'] for r in rows}|{report['job_id']}
    assert not ids.intersection(live.splitlines())
    owner=read(PREDECESSOR/'control/controller_process.json')
    if owner['host']==socket.gethostname():
        import fcntl
        with (PREDECESSOR/'control/controller.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return None
    return dict(status='PASS',utc=utc(),predecessor=str(PREDECESSOR),
        verification=pointer(PREDECESSOR/'report/verification.json'),
        report=pointer(PREDECESSOR/'report/results.json'),
        cases=pointer(PREDECESSOR/'planning/cases.json'),
        report_job_id=report['job_id'],all_twenty_complete=True,no_live_predecessor_jobs=True)

def require_release(run=RUN):
    release=read(run/'release.json')
    assert release['status']=='PASS' and release['all_twenty_complete']
    for key in ('verification','report','cases'):checked(release[key])
    assert read(run/'preflight.json')['status']=='PASS'

def release_if_ready(controller,rows):
    target=controller.run/'release.json'
    if not target.exists():
        evidence=predecessor_evidence()
        if evidence is None:
            write(controller.run/'dependency_status.json',dict(status='WAITING_FOR_FULL_30K_AND_REPORT',utc=utc(),
                held_jobs=[r.get('job_id') for r in rows if r.get('held_for_predecessor')]))
            return
        assert read(controller.run/'preflight.json')['status']=='PASS'
        write(target,evidence)
    require_release(controller.run)
    from .controller import TERMINAL
    for row in rows:
        if not row.get('held_for_predecessor') or row.get('released') or row['status'] in TERMINAL:continue
        assert row['stage'] in ('train_G1_A','train_G1_B')
        # Idempotent recovery: inspect before releasing; never submit a second job.
        output=subprocess.run(['/opt/slurm/bin/scontrol','show','job','-o',row['job_id']],text=True,capture_output=True,check=True).stdout
        if 'Reason=JobHeldUser' in output:
            result=subprocess.run(['/opt/slurm/bin/scontrol','release',row['job_id']],text=True,capture_output=True,check=True)
            row['release_stdout']=result.stdout
        else:
            assert any('JobState='+s in output for s in ('PENDING','RUNNING','COMPLETING','COMPLETED'))
        row.update(released=True,released_utc=utc(),release_sha256=digest(target))
        write(controller.state/'jobs.json',rows)
    write(controller.run/'dependency_status.json',dict(status='RELEASED',utc=utc(),receipt=pointer(target)))
