"""Read-only predecessor waiting; GPU submission is impossible until full completion."""
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from .common import *

def all_terminal_success(status,manifest,jobs,result):
    if status.get('status')!='COMPLETE':return False
    names={s['name'] for s in manifest['stages']}
    if set(status.get('stages',{}))!=names or any(v!='COMPLETE' for v in status['stages'].values()):return False
    if result.get('status')!='PASS' or result.get('cases')!=38:return False
    from .controller import TERMINAL
    if not jobs or any(r['status'] not in TERMINAL for r in jobs):return False
    for name in names:
        rows=[r for r in jobs if r['stage']==name and r['status']!='NOT_SUBMITTED']
        if not rows or rows[-1]['status']!='COMPLETED' or rows[-1].get('exit_code')!='0:0':return False
    return True

def owner_free(previous):
    receipt=read(previous/'control/controller_process.json');host=receipt['host']
    code="""import fcntl,json,os
from pathlib import Path
p=Path(PREVIOUS)/'control/controller.lock'
with p.open('a+') as f:
 try:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  print(json.dumps({'free':True}))
 except BlockingIOError:print(json.dumps({'free':False}))
""".replace('PREVIOUS',repr(str(previous)))
    if host==socket.gethostname():command=[sys.executable,'-c',code]
    else:command=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','HostKeyAlias=HPC_LOGIN_HOST',host,shlex.join([sys.executable,'-c',code])]
    p=subprocess.run(command,capture_output=True,text=True,check=True,timeout=30)
    return json.loads(p.stdout)['free']

def predecessor_ready():
    previous=PREVIOUS_GS
    status=read(previous/'control/status.json');manifest=read(previous/'control/execution_manifest.json');jobs=read(previous/'control/jobs.json')
    result=read(previous/'report/results.json') if (previous/'report/results.json').exists() else {}
    if not all_terminal_success(status,manifest,jobs,result):return None
    if not owner_free(previous):return None
    from scripts.gsfixer_multimode_reconstruction_20261023.controller import validate_envelope,verify_freeze
    ph=verify_freeze(ROOT,previous,manifest)
    for stage in manifest['stages']:
        row=[r for r in jobs if r['stage']==stage['name'] and r['status']!='NOT_SUBMITTED'][-1]
        validate_envelope(previous,stage,row,ph,'COMPLETE')
    job_ids=[str(r['job_id']) for r in jobs if r.get('job_id')]
    live=subprocess.run(['/opt/slurm/bin/squeue','-u','HPC_USER','-h','-o','%i'],capture_output=True,text=True,check=True,timeout=30)
    assert not set(job_ids)&set(live.stdout.split()),'Predecessor still has Slurm allocations'
    sacct=subprocess.run(['/opt/slurm/bin/sacct','-j',','.join(job_ids),'-n','-P','--format=JobIDRaw,State,ExitCode'],capture_output=True,text=True,check=True,timeout=30)
    accounting={row.split('|')[0]:row.split('|')[1:3] for row in sacct.stdout.splitlines() if '|' in row}
    for stage in manifest['stages']:
        row=[r for r in jobs if r['stage']==stage['name'] and r['status']!='NOT_SUBMITTED'][-1]
        assert accounting[str(row['job_id'])]==['COMPLETED','0:0']
    cases=read(previous/'planning/cases.json');assert len(cases)==38
    for task in cases:
        rec=read(previous/'cases'/task/'complete.json');assert rec['status']=='PASS' and rec['updates']==2000
        assert rec['actual_optimizer_steps']==[rec['parent_optimizer_steps'][0]+2000]
        for u in (0,1000,2000):
            ev=read(previous/'cases'/task/'evaluation'/f'{u:04d}.json');assert ev['status']=='PASS' and ev['updates']==u and ev['no_test_access']
    return dict(status='PASS',previous_verified_complete=True,utc=utc(),report=pointer(previous/'report/results.json'),
        cases=38,no_live_previous_jobs=True,owner_lock_free=True,source_freeze=pointer(previous/manifest['code_freeze']),
        actual_gpu_seconds=result['actual_gpu_seconds'])

def freeze_and_launch(proof):
    assert not (RUN/'launch.json').exists() and not (RUN/'control/jobs.json').exists()
    candidate=read(RUN/'planning/candidate_freeze.json')
    assert digest(RUN/'protocol.json')==candidate['protocol_sha256']
    for rel,sha in candidate['files'].items():assert digest(ROOT/rel)==sha,rel
    files=dict(candidate['files'])
    for source in [OLD/'planning/source_freeze.json',PREVIOUS_GS/'planning/source_freeze.json']:
        for rel,sha in read(source)['files'].items():
            assert digest(ROOT/rel)==sha,rel
            if rel in files:assert files[rel]==sha
            files[rel]=sha
    for p in (RUN/'planning/pairs').glob('*.json'):files[str(p.relative_to(ROOT))]=digest(p)
    write(RUN/'planning/source_freeze.json',dict(protocol_sha256=candidate['protocol_sha256'],files=files))
    write(RUN/'release.json',proof)
    with (RUN/'logs/controller.log').open('ab') as log:
        child=subprocess.Popen([sys.executable,'-B','-m',__package__+'.controller'],cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
    write(RUN/'launch.json',dict(pid=child.pid,host=socket.gethostname(),utc=utc(),previous_report=proof['report'],
        automatic_after_previous_complete=True,manifest=str(RUN/'planning/stages.json')))

def main():
    import fcntl
    with (RUN/'helper.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (RUN/'launch.json').exists(), 'Controller already launched'
        write(RUN/'helper_process.json',dict(pid=os.getpid(),host=socket.gethostname(),utc=utc()))
        deadline=time.monotonic()+72*3600
        while time.monotonic()<deadline:
            proof=predecessor_ready()
            if proof:
                freeze_and_launch(proof);write(RUN/'helper_status.json',dict(status='RELEASED',utc=utc()));return
            write(RUN/'helper_status.json',dict(status='WAITING_FOR_COMPLETE_PREDECESSOR',utc=utc(),gpu_submitted=False))
            time.sleep(120)
        write(RUN/'helper_status.json',dict(status='WAIT_TIMEOUT_NO_GPU_SUBMITTED',utc=utc()))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(RUN/'helper_failure.json',dict(error=repr(e),utc=utc()));raise
