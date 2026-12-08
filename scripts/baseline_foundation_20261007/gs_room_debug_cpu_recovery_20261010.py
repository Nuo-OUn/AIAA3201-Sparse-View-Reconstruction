"""Independent CPU handoff for the frozen room debug run; no scientific changes.

bootstrap is login-only; controller is CPU-debug-only. GPU jobs execute only
the frozen runner. All submissions use the unchanged shared submit_job.py.
Persistent exclusive claims deliberately forbid automatic retries.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).parent))
import submit_job as shared
import submit_gs_room_debug_20261010 as old

OUT = old.PARENT / 'debug_cpu_recovery_v1'
SELF = Path(__file__).resolve()
SHELL = SELF.with_suffix('.sh')
PREFIX = 'bf_gs_cpu_recovery_1010_'
ORIGINAL_JOB = '12963825'
CPU_LIMIT = 3
MANUAL_REVIEW = old.PARENT / 'review/debug_handoff_failure_20261010.json'
REVIEW_SHA = '09e422e193215752e0002b75afd249905352cfa4b0c7602ba1adf0eea4f0dbec'
TZ = timezone(timedelta(hours=8))
read, digest, require, save_new = old.read, old.digest, old.require, old.save_new


def now():
    return datetime.now(TZ).isoformat()


def atomic(path, value):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.state-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def failure(exc):
    return {'status': 'BLOCKED_NO_RETRY', 'type': type(exc).__name__,
            'message': str(exc), 'payload': getattr(exc, 'payload', None),
            'beijing': now(), 'job_id': os.environ.get('SLURM_JOB_ID'),
            'automatic_retry': False}


def deployment(create=False):
    old.deployment()
    require(digest(MANUAL_REVIEW) == REVIEW_SHA, 'Root manual recovery review changed')
    files = [SELF, SHELL, ROOT / 'scripts/submit_job.py', ROOT / 'scripts/runtime.sh', old.RUNNER]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    path = OUT / 'deployment_lock.json'
    if create:
        save_new(path, {'files_sha256': hashes, 'authorization_sha256': old.APPROVAL_SHA,
                        'old_deployment_sha256': digest(old.SUBMISSIONS / 'deployment_lock.json'),
                        'created_beijing': now()})
    else:
        frozen = read(path)
        require(frozen['files_sha256'] == hashes, 'Recovery source drift')
        require(frozen['old_deployment_sha256'] == digest(old.SUBMISSIONS / 'deployment_lock.json'),
                'Original deployment lock drift')
        require(frozen['authorization_sha256'] == old.APPROVAL_SHA, 'Authorization drift')


def command(kind, index):
    if kind == 'cpu':
        require(type(index) is int and 1 <= index <= CPU_LIMIT, 'CPU slice outside1..3')
        wall, cpus, memory, tail = 29, 2, '16G', ['controller', str(index)]
    elif kind == 'segment':
        require(type(index) is int and index in (2, 3), 'Only remaining segments2/3 permitted')
        wall, seconds = old.bounds(index)
        cpus, memory, tail = 4, '32G', ['gpu-segment', str(index), str(seconds)]
    else:
        require(kind == 'evaluate' and index == 1, 'Only one evaluation permitted')
        wall, cpus, memory, tail = 8, 4, '32G', ['gpu-evaluate']
    stage = PREFIX + kind + '_' + str(index)
    args = ['--stage', stage, '--cpus', str(cpus), '--mem', memory, '--time', f'00:{wall:02d}:00',
            '--queue-wait-minutes', '1440']
    if kind == 'cpu': args.append('--cpu-only')
    return args + ['--', 'bash', str(SHELL.relative_to(ROOT)), *tail]


def shared_call(args, evidence):
    """Preserve JSON Blocked payload, stdout and stderr even on exceptions."""
    import contextlib
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = shared.main(args)
    except Exception as exc:
        save_new(evidence, {**failure(exc), 'argv': args, 'stdout': out.getvalue(), 'stderr': err.getvalue()})
        raise
    record = {'argv': args, 'returncode': code, 'stdout': out.getvalue(), 'stderr': err.getvalue(), 'beijing': now()}
    try: record['result'] = json.loads(record['stdout'])
    except ValueError: record['result'] = None
    save_new(evidence, record)
    if code != 0 or not record['result']:
        raise shared.Blocked('SHARED_SUBMISSION_OR_PREFLIGHT_FAILED', shared_result=record['result'],
                             stdout=record['stdout'], stderr=record['stderr'], returncode=code)
    return record['result']


def forecast(result, kind, index):
    instant = datetime.now(TZ)
    duration = [16, 21] if kind == 'segment' and index == 2 else [3, 14] if kind == 'segment' else [2, 5] if kind == 'evaluate' else [0, 27]
    return {'job_id': result['job_id'], 'kind': kind, 'index': index, 'submitted_beijing': instant.isoformat(),
            'queue_wait': 'UNKNOWN; controller observes every60seconds', 'dependency_wait': 'NONE; predecessor verified terminal',
            'after_resources_minutes': duration,
            'if_immediate_finish_beijing': [(instant + timedelta(minutes=m)).isoformat() for m in duration],
            'remaining_training_estimate_minutes': [17, 20], 'remaining_evaluation_export_minutes': [2, 5],
            'remaining_batch_after_resources_minutes': [20, 25],
            'basis': 'Segment1 reached17165; post-densification0.0776854sec/step;12835steps~16.62min plus recovery/export.',
            'cpu_observation_bound_minutes': 87, 'training_max_segments_including_prior': 3,
            'training_reserved_wall_minutes_including_prior': 65, 'paid_CNY': 0,
            'wall_limits_are_not_completion_guarantees': True}


def submit(kind, index):
    deployment()
    folder = OUT / 'submissions' / f'{kind}_{index}'
    save_new(folder / 'claim.json', {'kind': kind, 'index': index, 'beijing': now(), 'automatic_retry': False})
    args = command(kind, index)
    # This real dry-run performs the unchanged shared scheduler/quota/budget
    # checks on this CPU host before any reservation or GPU submission.
    dry = shared_call(['--dry-run', *args], folder / 'preflight.json')
    require(dry.get('status') == 'DRY_RUN' and dry['resources']['partition'] == 'debug'
            and float(dry['cost_reserved_cny']) == 0, 'Unexpected preflight resources')
    result = shared_call(args, folder / 'process.json')
    require(result.get('status') == 'SUBMITTED' and result['resources']['partition'] == 'debug'
            and float(result['cost_reserved_cny']) == 0, 'Submission ambiguous; manual review required')
    save_new(folder / 'submission.json', result)
    save_new(folder / 'forecast.json', forecast(result, kind, index))
    return result


def terminal_state(job_id, jobs=None):
    jobs = shared.current_jobs() if jobs is None else jobs
    if any(str(r['job_id']) == str(job_id) for r in jobs): return None
    lines = shared.query(['sacct', '-X', '-n', '-P', '-j', str(job_id),
                          '--format=JobIDRaw,State,ElapsedRaw,AllocCPUS,AllocTRES'])
    rows = [line.split('|') for line in lines.splitlines() if line.split('|')[0] == str(job_id)]
    # Slurm accounting may lag behind disappearance from squeue. Read-only
    # observation remains bounded by the three CPU slices; never resubmit.
    if not rows: return None
    require(len(rows) == 1 and len(rows[0]) >= 5, 'Accounting malformed/ambiguous; no continuation')
    state = rows[0][1].split()[0].rstrip('+')
    return {'job_id': str(job_id), 'state': state, 'accounting': rows[0]} if state in shared.TERMINAL else None


def next_action(terminal, receipt, progress, index, job_id):
    # A post-training controller error may mark Slurm FAILED even though the
    # training receipt is complete. Valid scientific evidence controls restart.
    require(terminal and terminal['state'] in shared.TERMINAL, 'Predecessor not terminal')
    return old.decide(receipt, progress, index, job_id)


def no_competing_jobs(jobs, allowed):
    prefixes = ('p4_bf_gs_debug_1010_', 'p4_' + PREFIX)
    conflicts = [r for r in jobs if r['job_name'].startswith(prefixes) and str(r['job_id']) not in allowed]
    require(not conflicts, 'Another same-chain job exists: ' + json.dumps(conflicts))


def bootstrap():
    require(not os.environ.get('SLURM_JOB_ID'), 'Bootstrap must run on login host')
    old.deployment(); old.authorization()
    require(digest(MANUAL_REVIEW) == REVIEW_SHA, 'Manual recovery review missing/changed')
    manual = read(MANUAL_REVIEW)
    require(not OUT.exists(), 'Recovery namespace already exists; never restart bootstrap')
    jobs = shared.current_jobs(); no_competing_jobs(jobs, set())
    terminal = terminal_state(ORIGINAL_JOB, jobs)
    action, receipt = old.verify_segment(1, ORIGINAL_JOB)
    require(action == next_action(terminal, receipt, read(old.BASE / 'progress.json'), 1, ORIGINAL_JOB) == 'segment',
            'Original verified boundary does not permit continuation')
    require(receipt['completed_iteration'] == 17165, 'Unexpected original checkpoint')
    require(digest(old.BASE / 'segments/0001/receipt.json') == manual['receipt_sha256']
            and receipt['archive_checkpoint_sha256'] == manual['retained_checkpoint_sha256'],
            'Boundary differs from manually reviewed evidence')
    latest = old.BASE / 'training/checkpoints/latest.pth'
    require(digest(latest) == receipt['archive_checkpoint_sha256'], 'Latest differs from archive')
    require(not (old.BASE / 'segments/0002').exists(), 'Second segment already started')
    ledger = shared.read_ledger(ROOT / 'logs/budget_ledger.json')
    require(not any(r['stage'] == 'bf_gs_debug_1010_segment_0002' for r in ledger['jobs']),
            'Original segment2 has scheduler record; investigate before recovery')
    OUT.mkdir(parents=True)
    evidence = []
    paths = [MANUAL_REVIEW, old.BASE / 'segments/0001/receipt.json', old.BASE / 'progress.json',
             old.SUBMISSIONS / 'segment_0002/claim.json', old.SUBMISSIONS / 'advance_0001/claim.json',
             ROOT / ('logs/p4_bf_gs_debug_1010_segment_0001-' + ORIGINAL_JOB + '.err')]
    for i, path in enumerate(paths):
        require(path.is_file(), 'Required original evidence missing: ' + str(path))
        copied = OUT / 'original' / f'{i:02d}_{path.name}'
        copied.parent.mkdir(parents=True, exist_ok=True)
        with copied.open('xb') as f: f.write(path.read_bytes())
        evidence.append({'path': str(path), 'saved_copy': str(copied), 'sha256': digest(path)})
    save_new(OUT / 'review.json', {'status': 'PASS_VERIFIED_BOUNDARY_ONLY_HANDOFF_FAILED', 'beijing': now(),
        'original_terminal': terminal, 'receipt': receipt, 'retained_evidence': evidence,
        'live_jobs': jobs, 'latest_sha256': digest(latest), 'authorization_sha256': old.APPROVAL_SHA,
        'diagnosis': 'GPU-side scheduling query failed after a valid17165-step boundary; exact host cause UNVERIFIED.',
        'scientific_protocol_change': False, 'automatic_failure_retries': 0,
        'max_training_segments_total': 3, 'remaining_gpu_wall_minutes': [25, 15], 'cpu_slices': [29, 29, 29]})
    deployment(create=True)
    atomic(OUT / 'state.json', {'status': 'STARTING', 'cpu_index': 1, 'cpu_job_id': None,
           'active': {'kind': 'segment', 'index': 1, 'job_id': ORIGINAL_JOB}, 'beijing': now()})
    # The same flock prevents a quickly-starting child from reading pre-submit state.
    with lock(wait=False):
        result = submit('cpu', 1)
        state = read(OUT / 'state.json'); state.update(status='RUNNING', cpu_job_id=str(result['job_id']))
        atomic(OUT / 'state.json', state)
    print(json.dumps({'status': 'CPU_CONTROLLER_SUBMITTED', **forecast(result, 'cpu', 1)}))


@contextmanager
def lock(wait=True):
    import fcntl
    with (OUT / 'controller.lock').open('a') as f:
        acquired = False
        for attempt in range(16 if wait else 1):
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); acquired = True; break
            except BlockingIOError:
                if not wait or attempt == 15: raise RuntimeError('Another controller owns the handoff lock')
                time.sleep(1)
        try: yield
        finally:
            if acquired: fcntl.flock(f, fcntl.LOCK_UN)


def valid_owner(state, index, job_id):
    require(type(index) is int and 1 <= index <= CPU_LIMIT, 'CPU slice bound')
    require(state['status'] == 'RUNNING' and state['cpu_index'] == index
            and str(state['cpu_job_id']) == str(job_id), 'Stale/duplicate controller or failed state')


def verify_aggregate():
    done = read(old.BASE / 'completed.json')
    require(done.get('status') == 'PASS_COMPLETE_DEBUG_30K_CONTINUITY'
            and done.get('completed_iteration') == 30000
            and done.get('final_checkpoint', {}).get('iteration') == 30000
            and done['criteria_sha256'] == old.prepared(), 'Complete native30k aggregate required')
    require(digest(done['final_PLY']['path']) == done['final_PLY']['sha256'], 'Final PLY changed')
    return done


def controller(index):
    deployment()
    job = os.environ.get('SLURM_JOB_ID', '')
    require(job.isdigit() and os.environ.get('SLURM_JOB_PARTITION') == 'debug'
            and not os.environ.get('SLURM_JOB_GPUS'), 'CPU debug allocation required')
    start = time.monotonic()
    with lock():
        state = read(OUT / 'state.json'); valid_owner(state, index, job)
        while time.monotonic() - start < 26 * 60:
            deployment()
            jobs = shared.current_jobs()
            active = state['active']
            no_competing_jobs(jobs, {job, active['job_id']})
            term = terminal_state(active['job_id'], jobs)
            atomic(OUT / 'latest_observation.json', {'beijing': now(), 'cpu_job_id': job, 'active': active,
                                                    'terminal': term, 'live_jobs': jobs})
            if term:
                if active['kind'] == 'evaluate':
                    verify_aggregate()
                    result = read(old.BASE / 'evaluation/completed.json')
                    require(result['status'] == 'PASS_DEBUG_MODEL_NATIVE_EVALUATION_39PAIRS'
                            and result['frame_count'] == 39
                            and result['training_receipt_sha256'] == digest(old.BASE / 'completed.json'),
                            'Evaluation incomplete/changed')
                    state.update(status='COMPLETE', evaluation_sha256=digest(old.BASE / 'evaluation/completed.json'))
                    atomic(OUT / 'state.json', state)
                    save_new(OUT / 'completed.json', {'status': 'COMPLETE', 'beijing': now(), 'state': state,
                        'evaluation': result, 'terminal': term, 'all_submissions_free_debug': True})
                    print(json.dumps({'status': 'COMPLETE', 'metrics': result['metrics']})); return
                n = active['index']
                action, receipt = old.verify_segment(n, active['job_id'])
                require(action == next_action(term, receipt, read(old.BASE / 'progress.json'), n, active['job_id']),
                        'Handoff action mismatch')
                save_new(OUT / 'accepted' / f'segment_{n}.json', {'terminal': term, 'receipt': receipt,
                         'receipt_sha256': digest(old.BASE / f'segments/{n:04d}/receipt.json'), 'action': action})
                if action == 'stop':
                    state.update(status='PARTIAL_BUDGET_EXHAUSTED'); atomic(OUT / 'state.json', state)
                    save_new(OUT / 'PARTIAL_BUDGET_EXHAUSTED.json', state); return
                if action == 'evaluate':
                    # The frozen aggregate performs CPU-only checks and accepts
                    # any Slurm allocation. No progress file is rewritten here.
                    with (OUT / 'aggregate.log').open('x') as log:
                        subprocess.run([sys.executable, '-B', str(old.RUNNER), 'aggregate'], cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
                    verify_aggregate()
                kind, next_index = ('evaluate', 1) if action == 'evaluate' else ('segment', n + 1)
                result = submit(kind, next_index)
                state['active'] = {'kind': kind, 'index': next_index, 'job_id': str(result['job_id'])}
                atomic(OUT / 'state.json', state)
            time.sleep(60)
        if index == CPU_LIMIT:
            state.update(status='OBSERVATION_BOUND_EXHAUSTED'); atomic(OUT / 'state.json', state)
            save_new(OUT / 'OBSERVATION_BOUND_EXHAUSTED.json', state); return
        result = submit('cpu', index + 1)
        state.update(cpu_index=index + 1, cpu_job_id=str(result['job_id']))
        atomic(OUT / 'state.json', state)
        print(json.dumps({'status': 'CPU_HANDOFF', 'job_id': result['job_id']}))


def selftest():
    from unittest.mock import patch
    class Checks(unittest.TestCase):
        def pair(self, index=1, count=17165):
            r = {'index': index, 'job_id': '123', 'status': 'FULL_30000_REACHED' if count == 30000 else 'SEGMENT_COMPLETE',
                 'safe_checkpoint_verified': True, 'completed_iteration': count, 'iterations_end_inclusive': count,
                 'iterations_start_exclusive': 0, 'training_completed': count == 30000, 'protocol_hash': 'a'*64}
            p = {'completed_iteration': count, 'next_segment_index': index+1, 'protocol_hash': 'a'*64,
                 'status': 'AWAITING_AGGREGATE' if count == 30000 else 'READY_FOR_SEGMENT'}
            return r, p
        def test_failed_job_valid_boundary_continues(self):
            self.assertEqual(next_action({'state':'FAILED'}, *self.pair(), 1, '123'), 'segment')
        def test_running_never_continues(self):
            with self.assertRaises(RuntimeError): next_action(None, *self.pair(), 1, '123')
        def test_no_eval_before_complete(self):
            self.assertEqual(next_action({'state':'COMPLETED'}, *self.pair(2,29000), 2, '123'), 'segment')
        def test_no_fourth_segment(self):
            self.assertEqual(next_action({'state':'COMPLETED'}, *self.pair(3,29999), 3, '123'), 'stop')
            with self.assertRaises(RuntimeError): command('segment',4)
        def test_complete_evaluates_once(self):
            self.assertEqual(next_action({'state':'COMPLETED'}, *self.pair(2,30000), 2, '123'), 'evaluate')
            with self.assertRaises(RuntimeError): command('evaluate',2)
        def test_bad_receipt_fails(self):
            r,p=self.pair();r['safe_checkpoint_verified']=False
            with self.assertRaises(RuntimeError): next_action({'state':'FAILED'},r,p,1,'123')
        def test_cpu_bounds_and_owner(self):
            s={'status':'RUNNING','cpu_index':2,'cpu_job_id':'456'};valid_owner(s,2,'456')
            for i,j in [(1,'456'),(2,'455'),(4,'456')]:
                with self.assertRaises(RuntimeError): valid_owner(s,i,j)
            with self.assertRaises(RuntimeError): command('cpu',4)
        def test_claims_exclusive(self):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'claim.json';save_new(p,{'x':1})
                with self.assertRaises(FileExistsError):save_new(p,{'x':2})
        def test_payload_preserved(self):
            x=shared.Blocked('SCHEDULER_QUERY_FAILED',tool='sacctmgr',error='exact stderr')
            self.assertEqual(failure(x)['payload'],x.payload)
        def test_shared_exception_saved(self):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'call.json'; x=shared.Blocked('SCHEDULER_QUERY_FAILED',error='stderr42')
                with patch.object(shared,'main',side_effect=x):
                    with self.assertRaises(shared.Blocked):shared_call([],p)
                self.assertEqual(read(p)['payload']['error'],'stderr42')
        def test_shared_reported_failure_saved(self):
            def blocked(_):print(json.dumps({'status':'BLOCKED','reason':'X','error':'raw'}));return 3
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'call.json'
                with patch.object(shared,'main',side_effect=blocked):
                    with self.assertRaises(shared.Blocked):shared_call([],p)
                self.assertEqual(read(p)['result']['error'],'raw')
        def test_competing_chain_rejected(self):
            jobs=[{'job_id':'1','job_name':'p4_'+PREFIX+'segment_2'}]
            with self.assertRaises(RuntimeError):no_competing_jobs(jobs,set())
            no_competing_jobs(jobs,{'1'})
        def test_no_paid_or_dependency_arguments(self):
            for kind,index in [('cpu',1),('segment',2),('segment',3),('evaluate',1)]:
                args=command(kind,index);self.assertNotIn('--paid',args);self.assertNotIn('--afterany',args)
                self.assertEqual('--cpu-only' in args,kind=='cpu')
        def test_total_training_walls_unchanged(self):
            self.assertEqual(sum(old.bounds(i)[0] for i in (1,2,3)),65)
            self.assertEqual(old.bounds(2),(25,1200));self.assertEqual(old.bounds(3),(15,720))
        def test_accounting_lag_waits(self):
            with patch.object(shared,'query',return_value=''):
                self.assertIsNone(terminal_state('123',[]))
        def test_accounting_failed_is_terminal(self):
            with patch.object(shared,'query',return_value='123|FAILED|1217|4|cpu=4,gres/gpu=1|'):
                self.assertEqual(terminal_state('123',[])['state'],'FAILED')
        def test_failed_controller_state_rejected(self):
            with self.assertRaises(RuntimeError):valid_owner({'status':'BLOCKED_NO_RETRY','cpu_index':1,'cpu_job_id':'2'},1,'2')
        def controller_once(self, complete):
            from contextlib import nullcontext
            class EndObservation(Exception):pass
            r,p=self.pair(2,complete)
            expected='evaluate' if complete==30000 else 'segment'
            with tempfile.TemporaryDirectory() as d:
                out=Path(d);base=out/'base';save_new(base/'progress.json',p)
                save_new(base/'segments/0002/receipt.json',r)
                save_new(out/'state.json',{'status':'RUNNING','cpu_index':1,'cpu_job_id':'777',
                    'active':{'kind':'segment','index':2,'job_id':'123'}})
                env={'SLURM_JOB_ID':'777','SLURM_JOB_PARTITION':'debug','SLURM_JOB_GPUS':''}
                with patch.dict(globals(),OUT=out),patch.object(old,'BASE',base),patch.dict(os.environ,env), \
                     patch(__name__+'.deployment'),patch(__name__+'.lock',return_value=nullcontext()), \
                     patch.object(shared,'current_jobs',return_value=[]), \
                     patch(__name__+'.terminal_state',return_value={'state':'FAILED'}), \
                     patch.object(old,'verify_segment',return_value=(expected,r)), \
                     patch(__name__+'.submit',return_value={'job_id':'888'}) as sub, \
                     patch(__name__+'.verify_aggregate') as agg,patch.object(subprocess,'run') as run, \
                     patch.object(time,'sleep',side_effect=EndObservation):
                    with self.assertRaises(EndObservation):controller(1)
                    sub.assert_called_once_with(expected,1 if expected=='evaluate' else 3)
                    self.assertEqual(run.call_count,1 if complete==30000 else 0)
                    self.assertEqual(agg.call_count,1 if complete==30000 else 0)
                    if complete==30000:self.assertEqual(run.call_args.args[0][-1],'aggregate')
                self.assertEqual(read(out/'state.json')['active']['job_id'],'888')
        def test_full_controller_aggregates_before_eval(self):self.controller_once(30000)
        def test_partial_controller_never_aggregates(self):self.controller_once(29000)
        @unittest.skipUnless(os.name=='posix','Real POSIX flock is additionally exercised on HPC')
        def test_real_exclusive_controller_lock(self):
            with tempfile.TemporaryDirectory() as d, patch.dict(globals(),OUT=Path(d)):
                with lock(wait=False):
                    with self.assertRaises(RuntimeError):
                        with lock(wait=False):pass
                with lock(wait=False):pass
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    return 0 if result.wasSuccessful() else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['bootstrap','controller','verify','selftest'])
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    if args.mode=='selftest':return selftest()
    if args.mode=='bootstrap':bootstrap()
    elif args.mode=='controller':controller(args.index)
    else:deployment();print(json.dumps({'status':'PASS_RECOVERY_DEPLOYMENT'}))
    return 0


if __name__=='__main__':
    try: raise SystemExit(main())
    except Exception as exc:
        record=failure(exc)
        if OUT.exists():
            path=OUT / ('failure_' + (os.environ.get('SLURM_JOB_ID') or 'bootstrap') + '.json')
            if not path.exists():save_new(path,record)
        print(json.dumps(record,ensure_ascii=False),file=sys.stderr)
        raise SystemExit(2)
