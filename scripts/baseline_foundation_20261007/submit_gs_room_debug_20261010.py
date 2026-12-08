"""Fail-closed, one-child-at-a-time debug continuation; never retries failure.

prepare-submit -> probe-submit -> manual probe_review.json -> start.
Only successful segment jobs call advance. Every scheduler call uses submit_job.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009'
BASE = PARENT / 'gs_room_debug_v1'
SUBMISSIONS = PARENT / 'debug_submissions_20261010_v1'
APPROVAL = PARENT / 'debug_switch_approval_20261010.json'
APPROVAL_SHA = 'ea2a8a5af2ee70caa7b4327a321ddfd01f1eb52147140cc16ae6c1065374cf05'
RUNNER = ROOT / 'scripts/baseline_foundation_20261007/gs_room_debug_followthrough_20261010.py'
SHELL = ROOT / 'scripts/baseline_foundation_20261007/gs_room_debug_chain_20261010.sh'
ARCHIVE = ROOT / 'archives/gs_room_debug_20261010/checkpoints'
WALL = (25, 25, 15)
COMPUTE = (1200, 1200, 720)
TZ = timezone(timedelta(hours=8))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def save_new(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def authorization():
    require(digest(APPROVAL) == APPROVAL_SHA, 'Authorization changed')
    a = read(APPROVAL)
    require(a['approved'] is True and a['paid_compute_CNY'] == 0, 'Free-debug authorization required')
    require(a['segment_wall_minutes'] == list(WALL), 'Authorized wall limits changed')
    require(a['segment_compute_max_seconds'] == list(COMPUTE), 'Authorized compute limits changed')
    require(a['full_training_max_segments'] == 3 and a['full_training_max_GPU_minutes'] == 65,
            'Authorized full-training envelope changed')
    require(a['automatic_failure_retries'] == 0 and a['scientific_protocol_change'] is False,
            'Scope mismatch')
    return a


def deployment(create=False):
    authorization()
    tracked = [Path(__file__).resolve(), RUNNER, SHELL, ROOT / 'scripts/submit_job.py', ROOT / 'scripts/runtime.sh']
    current = {p.relative_to(ROOT).as_posix(): digest(p) for p in tracked}
    lock = SUBMISSIONS / 'deployment_lock.json'
    if create:
        save_new(lock, {'files_sha256': current, 'authorization_sha256': APPROVAL_SHA,
                        'created_beijing': datetime.now(TZ).isoformat()})
    else:
        old = read(lock)
        require(old['files_sha256'] == current and old['authorization_sha256'] == APPROVAL_SHA,
                'Deployment drift; no submission or execution allowed')


def claim(path, mode):
    """Persistent exclusive claim; ambiguity must be resolved by a human."""
    save_new(path, {'mode': mode, 'claimed_beijing': datetime.now(TZ).isoformat(),
                    'automatic_retries': 0})


def bounds(index):
    require(type(index) is int and 1 <= index <= 3, 'Segment outside authorized range')
    return WALL[index - 1], COMPUTE[index - 1]


def prepared():
    plan_path = BASE / 'criteria.json'
    plan = read(plan_path)
    require(plan.get('status') == 'PREPARED_AWAITING_REAL_RESUME_PROBE'
            and plan.get('iterations') == 30000 and plan.get('seed') == 0,
            'Frozen30000step preparation required')
    require(Path(plan['archive_root']).resolve() == ARCHIVE.resolve(), 'Unexpected recovery archive')
    return digest(plan_path)


def decide(receipt, progress, index, job_id):
    """Pure validation, also exercised without HPC by selftest."""
    bounds(index)
    require(receipt['index'] == index, 'Wrong receipt segment')
    require(str(receipt['job_id']) == str(job_id) and re.fullmatch(r'[1-9][0-9]*', str(job_id)),
            'Receipt must belong to the executing Slurm job')
    require(receipt['status'] in {'SEGMENT_COMPLETE', 'FULL_30000_REACHED'}, 'Segment did not succeed')
    require(receipt['safe_checkpoint_verified'] is True, 'No verified recovery checkpoint')
    completed = receipt['completed_iteration']
    require(type(completed) is int and 0 < completed <= 30000, 'Invalid completed iteration')
    require(receipt['iterations_end_inclusive'] == completed, 'End iteration mismatch')
    require(type(receipt['iterations_start_exclusive']) is int
            and 0 <= receipt['iterations_start_exclusive'] < completed, 'No positive progress')
    require(progress['completed_iteration'] == completed, 'Progress/receipt disagree')
    require(progress['next_segment_index'] == index + 1, 'Wrong continuation index')
    require(progress['protocol_hash'] == receipt['protocol_hash'] and
            re.fullmatch(r'[0-9a-f]{64}', receipt['protocol_hash']), 'Protocol mismatch')
    full = receipt['training_completed']
    require(type(full) is bool and full == (completed == 30000), 'Completion flag inconsistent')
    require((receipt['status'] == 'FULL_30000_REACHED') == full, 'Completion status inconsistent')
    require(progress.get('status') == ('AWAITING_AGGREGATE' if full else 'READY_FOR_SEGMENT'),
            'Failed or unexpected progress state')
    if full:
        return 'evaluate'
    return 'stop' if index == 3 else 'segment'


def verify_segment(index, job_id):
    receipt = read(BASE / f'segments/{index:04d}/receipt.json')
    progress = read(BASE / 'progress.json')
    action = decide(receipt, progress, index, job_id)
    require(receipt['criteria_sha256'] == prepared(), 'Segment criteria hash mismatch')
    checkpoint = Path(receipt['archive_checkpoint_path']).resolve()
    require(checkpoint.is_relative_to(ARCHIVE.resolve()), 'Checkpoint outside designated archive')
    require(digest(checkpoint) == receipt['archive_checkpoint_sha256'], 'Archived checkpoint hash mismatch')
    prior_end = 0
    for n in range(1, index + 1):
        r = read(BASE / f'segments/{n:04d}/receipt.json')
        require(r['index'] == n and r['iterations_start_exclusive'] == prior_end,
                'Segment chain missing or overlapping')
        require(r['protocol_hash'] == receipt['protocol_hash'] and r['safe_checkpoint_verified'] is True,
                'Prior segment protocol or checkpoint invalid')
        require(r['criteria_sha256'] == receipt['criteria_sha256'], 'Prior segment criteria drift')
        require(r['status'] in {'SEGMENT_COMPLETE', 'FULL_30000_REACHED'}, 'Prior segment failed')
        prior_end = r['iterations_end_inclusive']
    return action, receipt


def probe_review():
    result_path = BASE / 'probe/completed.json'
    review = read(BASE / 'probe_review.json')
    require(review.get('approved') is True and review.get('authorization_sha256') == APPROVAL_SHA,
            'Explicit manual probe review required')
    require(review.get('probe_completed_sha256') == digest(result_path), 'Probe review does not match current result')
    result = read(result_path)
    require(result.get('status') == 'PASS_ACTUAL_RESUME_BOUNDARY_AND_FORK_REPLAY'
            and result.get('criteria_sha256') == prepared(), 'Successful actual recovery probe required')
    progress = read(BASE / 'progress.json')
    require(progress.get('status') == 'READY_FOR_SEGMENT' and progress.get('completed_iteration') == 0
            and progress.get('next_segment_index') == 1, 'Fresh verified probe required before start')
    return result


def queue_candidates(sinfo_output, node_details, cpus):
    """Capacity proves queue eligibility, never claims currently free resources."""
    snapshots, candidates = [], []
    for line in sinfo_output.splitlines():
        fields = line.strip().split('|')
        require(len(fields) == 3, 'Malformed debug node listing')
        node, state, gres = fields
        row = {'node': node, 'state': state, 'gres': gres}
        snapshots.append(row)
        if state.lower() not in {'allocated', 'mixed', 'idle'} or 'gpu:a40:' not in gres:
            continue
        tokens = dict(token.split('=', 1) for token in node_details(node).split() if '=' in token)
        node_state = tokens.get('State', '').upper()
        if node_state not in {'ALLOCATED', 'MIXED', 'IDLE'}:
            continue
        configured = dict(item.split('=', 1) for item in tokens.get('CfgTRES', '').split(',') if '=' in item)
        if int(configured.get('gres/gpu:a40', '0')) >= 1 and int(tokens.get('CPUTot', '0')) >= cpus:
            row['configured_gpu_a40'] = int(configured['gres/gpu:a40'])
            row['configured_cpus'] = int(tokens['CPUTot'])
            row['actual_allocated_TRES'] = tokens.get('AllocTRES', '')
            candidates.append(node)
    return {'nodes_checked': snapshots, 'eligible_nodes': [], 'eligible_for_queue': candidates,
            'availability': 'WAIT_FOR_VERIFIED_PARENT_AND_SCHEDULER; no free GPU asserted'}


def adapt_preflight(shared):
    original = shared.preflight_debug
    def queued(cpu_only, cpus):
        try:
            return original(cpu_only, cpus)
        except shared.Blocked as exc:
            if cpu_only or exc.payload.get('reason') != 'DEBUG_A40_UNAVAILABLE':
                raise
            result = queue_candidates(
                shared.query(['sinfo', '-h', '-p', 'debug', '-N', '-o', '%N|%T|%G']),
                lambda node: shared.query(['scontrol', 'show', 'node', node, '-o']), cpus)
            if not result['eligible_for_queue']:
                raise
            result['original_availability_failure'] = exc.payload
            return result
    return queued


def queue_helper(argv):
    """Isolated scheduling adapter; shared ledger/dependency validation is intact."""
    deployment()
    # Only exact child commands from this chain may use the queue fallback.
    job = os.environ.get('SLURM_JOB_ID', '')
    require(re.fullmatch(r'[1-9][0-9]*', job), 'Queue adapter requires executing parent job')
    require(len(argv) > 3 and argv[0] == '--stage', 'Expected bounded child submission')
    stage = argv[1]
    match = re.fullmatch(r'bf_gs_debug_1010_segment_(0002|0003)', stage)
    if match:
        index = int(match.group(1)); parent_index = index - 1
        action, _ = verify_segment(parent_index, job)
        require(action == 'segment', 'Verified parent does not permit another training segment')
        wall, seconds = bounds(index)
        tail = ['segment', str(index), str(seconds)]
    else:
        require(stage == 'bf_gs_debug_1010_evaluate', 'Only bounded continuation/evaluation children allowed')
        completed = read(BASE / 'completed.json')
        require(completed.get('status') == 'PASS_COMPLETE_DEBUG_30K_CONTINUITY'
                and completed.get('final_checkpoint', {}).get('iteration') == 30000
                and completed.get('criteria_sha256') == prepared(), 'Verified aggregate required')
        parent = completed['segments'][-1]; parent_index = parent['index']; bounds(parent_index)
        receipt = read(BASE / f'segments/{parent_index:04d}/receipt.json')
        require(parent == receipt and str(receipt['job_id']) == job
                and receipt['status'] == 'FULL_30000_REACHED' and receipt['safe_checkpoint_verified'] is True
                and receipt['protocol_hash'] == completed['protocol_hash'], 'Evaluation parent mismatch')
        require(digest(receipt['archive_checkpoint_path']) == receipt['archive_checkpoint_sha256'],
                'Evaluation parent checkpoint changed')
        progress = read(BASE / 'progress.json')
        require(progress.get('status') == 'TRAINING_VERIFIED_AWAITING_EVALUATION'
                and progress.get('completed_iteration') == 30000, 'Evaluation progress mismatch')
        wall = 8; tail = ['evaluate']
    expected = ['--stage', stage, '--cpus', '4', '--mem', '32G', '--time', f'00:{wall:02d}:00',
                '--queue-wait-minutes', '1440', '--afterany', job,
                '--', 'bash', str(SHELL.relative_to(ROOT)), *tail]
    require(argv == expected, 'Queue adapter rejected changed resources/dependency/command')
    require((SUBMISSIONS / f'advance_{parent_index:04d}/claim.json').is_file(), 'No controller handoff claim')
    sys.path.insert(0, str(ROOT / 'scripts'))
    import submit_job as shared
    original = shared.preflight_debug
    shared.preflight_debug = adapt_preflight(shared)
    try:
        # This still locks/reconciles the shared ledger, validates afterany,
        # checks live quotas/storage, and submits with the original zero rate.
        return shared.main(argv)
    finally:
        shared.preflight_debug = original


def submit(mode, index=None, afterany=None):
    deployment()
    cpu = mode == 'prepare'
    wall, max_seconds = bounds(index) if mode == 'segment' else (8, None)
    suffix = f'segment_{index:04d}' if mode == 'segment' else mode
    stage = 'bf_gs_debug_1010_' + suffix
    out = SUBMISSIONS / suffix
    claim(out / 'claim.json', suffix)
    sys.path.insert(0, str(ROOT / 'scripts'))
    from submit_job import query, current_jobs, storage_preflight, read_ledger, committed_cost
    # The central submitter repeats these live checks under its shared ledger lock.
    ledger = read_ledger(ROOT / 'logs/budget_ledger.json')
    scheduling = ROOT.parent / 'EXPERIMENT_SCHEDULING.md'
    evidence = {'jobs': current_jobs(), 'storage': storage_preflight(),
                'debug_qos': query(['sacctmgr', '-n', '-P', 'show', 'qos', 'debug',
                                   'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
                'budget_config': read(ROOT / 'configs/budget.json'),
                'committed_lifetime_cny': str(committed_cost(ledger)),
                'budget_ledger_sha256': digest(ROOT / 'logs/budget_ledger.json'),
                'new_reserved_cny': 0, 'beijing_daily_ceiling_cny': 15,
                'scheduling_document_sha256': digest(scheduling),
                'scheduling_document': scheduling.read_text(encoding='utf-8'),
                'authorization_sha256': APPROVAL_SHA, 'automatic_failure_retries': 0}
    save_new(out / 'preflight.json', evidence)
    python = str(ROOT / 'envs/part1/bin/python')
    command = [python, '-B', 'scripts/submit_job.py', '--stage', stage,
               '--cpus', '2' if cpu else '4', '--mem', '16G' if cpu else '32G',
               '--time', f'00:{wall:02d}:00', '--queue-wait-minutes', '1440']
    if cpu:
        command += ['--cpu-only']
    if afterany:
        command += ['--afterany', str(afterany)]
    command += ['--', 'bash', str(SHELL.relative_to(ROOT)), mode]
    if mode == 'segment':
        command += [str(index), str(max_seconds)]
    if afterany:
        command = [python, '-B', str(Path(__file__).relative_to(ROOT)), '_queue_helper', *command[3:]]
    save_new(out / 'command.json', command)
    child = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    save_new(out / 'process.json', {'returncode': child.returncode, 'stdout': child.stdout, 'stderr': child.stderr})
    require(child.returncode == 0, 'Submission failed/ambiguous; claim retained. Do not retry automatically.')
    result = json.loads(child.stdout)
    require(result['status'] == 'SUBMITTED' and result['resources']['partition'] == 'debug'
            and float(result['cost_reserved_cny']) == 0, 'Unexpected scheduler submission result')
    save_new(out / 'submission.json', result)
    now = datetime.now(TZ)
    duration = (1, 4) if cpu else (2, 5) if mode in {'probe', 'evaluate'} else ((12, 22) if index < 3 else (4, 14))
    forecast = {'job_id': result['job_id'], 'mode': mode, 'segment_index': index,
                'submitted_beijing': now.isoformat(), 'queue_wait': 'UNKNOWN',
                'dependency_wait': f'afterany:{afterany}; predecessor is finishing' if afterany else 'NONE',
                'after_resources_minutes': list(duration),
                'if_immediately_available_finish_beijing': [(now + timedelta(minutes=m)).isoformat() for m in duration],
                'computation': f'bounded at {max_seconds} seconds; may finish early at step30000' if mode == 'segment' else 'CPU prepare or measured short GPU validation',
                'checkpoint_export_submission_overhead_minutes': [0, 2] if mode == 'segment' else [0, 1],
                'full_training_compute_with_recovery_minutes': [40, 60],
                'remaining_evaluation_minutes': [2, 5],
                'remaining_batch_queue_wait': 'UNKNOWN at each future segment; no guaranteed absolute completion time',
                'wall_limit_minutes': wall, 'wall_limit_is_not_eta': True,
                'full_training_reservation_hard_minutes': 65, 'paid_cny': 0,
                'basis': 'Prior native room30k 33.5min; project continuation planning estimate. Update from segment measurements.'}
    save_new(out / 'forecast.json', forecast)
    print(json.dumps(forecast, ensure_ascii=False))


def advance(index):
    deployment()
    job = os.environ.get('SLURM_JOB_ID', '')
    action, receipt = verify_segment(index, job)
    claim(SUBMISSIONS / f'advance_{index:04d}/claim.json', action)
    if action == 'stop':
        save_new(BASE / 'PARTIAL_BUDGET_EXHAUSTED.json',
                 {'status': 'PARTIAL_BUDGET_EXHAUSTED', 'completed_iteration': receipt['completed_iteration'],
                  'last_segment': index, 'last_job_id': job, 'automatic_retry': False,
                  'archive_checkpoint_path': receipt['archive_checkpoint_path'],
                  'next_step': 'Review retained checkpoint and obtain an additional execution decision.'})
        print(json.dumps({'status': 'PARTIAL_BUDGET_EXHAUSTED', 'submitted': False}))
        return
    if action == 'evaluate':
        subprocess.run([str(ROOT / 'envs/part1/bin/python'), '-B', str(RUNNER), 'aggregate'], cwd=ROOT, check=True)
        completed = read(BASE / 'completed.json')
        require(completed.get('status') == 'PASS_COMPLETE_DEBUG_30K_CONTINUITY'
                and completed.get('final_checkpoint', {}).get('iteration') == 30000
                and completed.get('criteria_sha256') == prepared()
                and completed.get('protocol_hash') == receipt['protocol_hash'],
                'Aggregate lacks complete30000 evidence')
        submit('evaluate', afterany=job)
    else:
        submit('segment', index=index + 1, afterany=job)


def selftest():
    class Checks(unittest.TestCase):
        def pair(self, index=1, complete=10000):
            r = {'index': index, 'job_id': '123', 'status': 'FULL_30000_REACHED' if complete == 30000 else 'SEGMENT_COMPLETE',
                 'safe_checkpoint_verified': True, 'completed_iteration': complete,
                 'iterations_end_inclusive': complete, 'iterations_start_exclusive': 0,
                 'training_completed': complete == 30000, 'protocol_hash': 'a' * 64}
            p = {'completed_iteration': complete, 'next_segment_index': index + 1, 'protocol_hash': 'a' * 64,
                 'status': 'AWAITING_AGGREGATE' if complete == 30000 else 'READY_FOR_SEGMENT'}
            return r, p
        def test_next_limits(self):
            self.assertEqual([bounds(i) for i in (1, 2, 3)], [(25, 1200), (25, 1200), (15, 720)])
            for i in (0, 4, True):
                with self.assertRaises(RuntimeError): bounds(i)
        def test_no_fourth_submission(self):
            self.assertEqual(decide(*self.pair(3, 29000), 3, '123'), 'stop')
        def test_first_full_evaluates(self):
            self.assertEqual(decide(*self.pair(1, 30000), 1, '123'), 'evaluate')
        def test_next_segment(self):
            self.assertEqual(decide(*self.pair(), 1, '123'), 'segment')
        def test_failed_receipt(self):
            r, p = self.pair(); r['status'] = 'FAILED'
            with self.assertRaises(RuntimeError): decide(r, p, 1, '123')
        def test_wrong_index(self):
            r, p = self.pair(); r['index'] = 2
            with self.assertRaises(RuntimeError): decide(r, p, 1, '123')
        def test_wrong_job(self):
            with self.assertRaises(RuntimeError): decide(*self.pair(), 1, '124')
        def test_mismatched_protocol(self):
            r, p = self.pair(); p['protocol_hash'] = 'b' * 64
            with self.assertRaises(RuntimeError): decide(r, p, 1, '123')
        def test_no_checkpoint(self):
            r, p = self.pair(); r['safe_checkpoint_verified'] = False
            with self.assertRaises(RuntimeError): decide(r, p, 1, '123')
        def test_failed_progress(self):
            r, p = self.pair(); p['status'] = 'FAILED'
            with self.assertRaises(RuntimeError): decide(r, p, 1, '123')
        def test_duplicate_claim(self):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'claim.json'; claim(path, 'test')
                with self.assertRaises(FileExistsError): claim(path, 'test')
        def test_allocated_capacity_is_queue_only(self):
            result = queue_candidates('n1|allocated|gpu:a40:2',
                lambda _: 'State=ALLOCATED CPUTot=64 CPUAlloc=64 CfgTRES=cpu=64,gres/gpu:a40=2 AllocTRES=cpu=64,gres/gpu=2', 4)
            self.assertEqual(result['eligible_for_queue'], ['n1'])
            self.assertEqual(result['eligible_nodes'], [])
        def test_bad_node_states_rejected(self):
            for state in ('drained', 'down', 'allocated*', 'mixed+drain', 'reserved'):
                result = queue_candidates(f'n1|{state}|gpu:a40:2', lambda _: '', 4)
                self.assertEqual(result['eligible_for_queue'], [])
        def test_healthy_listing_drain_detail_rejected(self):
            result = queue_candidates('n1|mixed|gpu:a40:2',
                lambda _: 'State=MIXED+DRAIN CPUTot=64 CfgTRES=gres/gpu:a40=2', 4)
            self.assertEqual(result['eligible_for_queue'], [])
        def test_missing_gpu_or_cpu_capacity_rejected(self):
            for cfg in ('State=IDLE CPUTot=3 CfgTRES=gres/gpu:a40=2',
                        'State=IDLE CPUTot=64 CfgTRES=gres/gpu:a100=2'):
                result = queue_candidates('n1|idle|gpu:a40:2', lambda _: cfg, 4)
                self.assertEqual(result['eligible_for_queue'], [])
        def test_preflight_original_success_unchanged(self):
            from types import SimpleNamespace
            original = {'marker': object()}
            self.assertIs(adapt_preflight(SimpleNamespace(preflight_debug=lambda *_: original))(False, 4), original)
        def test_unrelated_blocks_never_overridden(self):
            from types import SimpleNamespace
            class Blocked(Exception):
                def __init__(self, reason): self.payload = {'reason': reason}
            for reason, cpu in [('QUOTA_FAILED', False), ('DEBUG_CPU_UNAVAILABLE', True), ('DEBUG_A40_UNAVAILABLE', True)]:
                def blocked(*_): raise Blocked(reason)
                fake = SimpleNamespace(preflight_debug=blocked, Blocked=Blocked)
                with self.assertRaises(Blocked): adapt_preflight(fake)(cpu, 4)
        def test_only_gpu_availability_uses_fallback(self):
            from types import SimpleNamespace
            class Blocked(Exception):
                def __init__(self): self.payload = {'reason': 'DEBUG_A40_UNAVAILABLE'}
            def blocked(*_): raise Blocked()
            def query(args):
                return ('n1|allocated|gpu:a40:2' if args[0] == 'sinfo' else
                        'State=ALLOCATED CPUTot=64 CPUAlloc=64 CfgTRES=gres/gpu:a40=2 AllocTRES=gres/gpu=2')
            fake = SimpleNamespace(preflight_debug=blocked, Blocked=Blocked, query=query)
            self.assertEqual(adapt_preflight(fake)(False, 4)['eligible_for_queue'], ['n1'])
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_queue_helper':
        return queue_helper(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare-submit', 'probe-submit', 'start', 'advance', 'verify-deployment', 'selftest'])
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.mode == 'selftest':
        return selftest()
    if args.mode == 'prepare-submit':
        deployment(create=True); submit('prepare')
    elif args.mode == 'probe-submit':
        deployment(); prepared()
        require(read(BASE / 'progress.json').get('status') == 'PROBE_REQUIRED', 'Probe already run or failed')
        submit('probe')
    elif args.mode == 'start':
        deployment(); probe_review(); submit('segment', index=1)
    elif args.mode == 'advance':
        advance(args.index)
    else:
        deployment(); print(json.dumps({'status': 'PASS_DEPLOYMENT_HASHES'}))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(json.dumps({'status': 'BLOCKED_NO_RETRY', 'reason': str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
