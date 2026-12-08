"""Two-chain prequeue safety without contacting Slurm or launching jobs."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import queue_ready as q


class QueueReadyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'configs').mkdir()
        (self.root / 'input.json').write_text('{}')
        self.names = ['eval_first', 'eval_second', 'test_third', 'smoke_init_omega']
        self.stages = [self.stage(n) for n in ['eval_root_a', 'eval_root_b', *self.names]]
        self.by = {s['name']: s for s in self.stages}
        self.plan = {'stages': self.stages, 'max_queue_retries': 2}
        self.write('configs/pipeline.json', self.plan)
        self.write('configs/part1.json', {'status': 'locked'})
        self.write('configs/budget.json', {'enabled': True, 'max_total_cny': 10})
        self.ledger = {'jobs': [self.record('eval_root_a', '10'), self.record('eval_root_b', '11')]}
        self.jobs = [self.live(r) for r in self.ledger['jobs']]
        self.calls = []
        self.responses = []
        for mocker in [patch.object(q, 'ROOT', self.root), patch.object(q, 'execution_guard'),
                       patch.object(q, 'snapshot', self.snapshot), patch.object(q.submit, 'query', self.details),
                       patch.object(q.subprocess, 'run', self.run_wrapper)]:
            mocker.start()
            self.addCleanup(mocker.stop)

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def stage(self, name):
        smoke = name.startswith('smoke_')
        return {'name': name, 'command': ['python', '-m', 'p4.evaluate', '--split', 'validation', '--iteration', '1000'],
                'outputs': [{'path': name + '.json'}], 'requires': [{'path': 'input.json'}], 'depends': [],
                'cpu_only': False, 'formal': not smoke, 'prefer_debug': smoke,
                'time': '00:08:00', 'cpus': 4, 'mem': '24G', 'max_attempts': 1}

    def record(self, name, job_id, **extra):
        return {'stage': name, 'job_id': job_id, 'job_name': 'p4_' + name, 'status': 'SUBMITTED',
                'cpu_only': False, 'partition': 'i64m1tga40u', 'cost_reserved_cny': '0.08',
                'cost_actual_cny': None, 'command': self.by[name]['command'], **extra}

    def live(self, record):
        return {'job_id': record['job_id'], 'job_name': record['job_name'], 'partition': record['partition'], 'state': 'PENDING'}

    def snapshot(self):
        return copy.deepcopy(self.ledger), copy.deepcopy(self.jobs)

    def details(self, command):
        row = next(r for r in self.ledger['jobs'] if r['job_id'] == command[3])
        dep = 'afterany:' + row['afterany_job_id'] + '(unfulfilled)' if row.get('afterany_job_id') else '(null)'
        return 'ReqTRES=cpu=4,gres/gpu=1,gres/gpu:a40=1 Dependency=' + dep

    def run_wrapper(self, command, **kwargs):
        self.calls.append(command)
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return SimpleNamespace(returncode=3, stdout=json.dumps(response))
        name = command[command.index('--stage') + 1]
        parent = command[command.index('--afterany') + 1]
        row = self.record(name, str(20 + len(self.calls) - 1), afterany_job_id=parent)
        self.ledger['jobs'].append(row)
        self.jobs.append(self.live(row))
        return SimpleNamespace(returncode=0, stdout=json.dumps({'status': 'SUBMITTED', 'job_id': row['job_id']}))

    def test_dry_plan_never_submits_and_represents_future_chain_edges(self):
        result = q.queue(self.names)
        self.assertEqual(result['status'], 'PLANNED')
        self.assertEqual(self.calls, [])
        self.assertEqual([r['afterany_job_id'] for r in result['stages']], ['10', '11', 'planned:eval_first', 'planned:eval_second'])
        self.assertIsNone(result['receipt'])

    def test_execute_builds_two_nonbranching_chains_and_no_debug_paid_fallback(self):
        result = q.queue(self.names, True)
        self.assertEqual(result['status'], 'SUBMITTED')
        self.assertEqual([r['afterany_job_id'] for r in result['stages']], ['10', '11', '20', '21'])
        self.assertTrue(all('--paid' in c for c in self.calls[:3]))
        self.assertNotIn('--paid', self.calls[3])
        self.assertEqual(len(self.jobs), 6)
        self.assertEqual(json.loads(Path(result['receipt']).read_text())['stages'], result['stages'])

    def test_missing_complete_and_exhausted_stages_block_before_submission(self):
        (self.root / 'input.json').unlink()
        self.assertEqual(q.queue(self.names, True)['status'], 'BLOCKED')
        (self.root / 'input.json').write_text('{}')
        (self.root / 'eval_first.json').write_text('{}')
        self.assertIn('already complete', q.queue(self.names, True)['reason'])
        (self.root / 'eval_first.json').unlink()
        self.ledger['jobs'].append(self.record('eval_first', '9', status='FAILED', cost_actual_cny='0.01'))
        self.assertIn('retry allowance', q.queue(self.names, True)['reason'])
        self.assertFalse(self.calls)

    def test_untracked_project_job_and_unknown_submission_block(self):
        self.jobs.append({'job_id': '99', 'job_name': 'p4_unknown', 'partition': 'debug', 'state': 'PENDING'})
        self.assertIn('Untracked', q.queue(self.names)['reason'])
        self.jobs.pop()
        self.ledger['jobs'][0]['status'] = 'UNKNOWN_SUBMISSION'
        self.assertIn('Uncertain', q.queue(self.names)['reason'])

    def test_live_dependency_mismatch_and_fanout_block(self):
        for name, job_id in [('eval_first', '20'), ('eval_second', '21')]:
            row = self.record(name, job_id, afterany_job_id='10')
            self.ledger['jobs'].append(row)
            self.jobs.append(self.live(row))
        self.assertIn('fanout', q.queue(['test_third'])['reason'])
        self.ledger['jobs'].pop(); self.jobs.pop()
        with patch.object(q.submit, 'query', return_value='ReqTRES=gres/gpu=1,gres/gpu:a40=1 Dependency=(null)'):
            self.assertIn('dependency differs', q.queue(['test_third'])['reason'])

    def test_unrelated_jobs_count_toward_total_limit_and_budget_is_cumulative(self):
        self.jobs.extend({'job_id': str(30+i), 'job_name': 'other', 'partition': 'debug', 'state': 'PENDING'} for i in range(4))
        self.assertIn('seven', q.queue(self.names)['reason'])
        self.jobs = self.jobs[:2]
        self.ledger['jobs'].append({'stage': 'old', 'job_id': '99', 'status': 'COMPLETED', 'cost_actual_cny': '9.80'})
        self.assertIn('budget', q.queue(self.names)['reason'])

    def test_ambiguous_timeout_is_saved_and_never_retried(self):
        self.responses = [subprocess.TimeoutExpired('wrapper', 100)]
        result = q.queue(self.names, True)
        self.assertEqual(result['status'], 'UNKNOWN_SUBMISSION')
        self.assertEqual(len(self.calls), 1)
        self.assertIn('TimeoutExpired', result['stages'][0]['response']['reason'])
        self.assertTrue(Path(result['receipt']).exists())

    def test_debug_block_does_not_fall_back_to_paid(self):
        self.responses = [{'status': 'BLOCKED', 'reason': 'DEBUG_A40_UNAVAILABLE'}]
        result = q.queue(['smoke_init_omega'], True)
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn('--paid', self.calls[0])

    def test_partial_preflight_failure_retains_submitted_evidence(self):
        original = self.snapshot
        def changed_snapshot():
            if self.calls:
                self.jobs[:] = [j for j in self.jobs if j['job_id'] != '11']
            return original()
        with patch.object(q, 'snapshot', changed_snapshot):
            result = q.queue(self.names, True)
        self.assertEqual(result['status'], 'PARTIAL_BLOCKED')
        self.assertEqual(len(result['stages']), 1)
        self.assertEqual(json.loads(Path(result['receipt']).read_text())['status'], 'PARTIAL_BLOCKED')


if __name__ == '__main__':
    unittest.main()
