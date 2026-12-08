"""GPU queue lanes are validated and reserved without contacting Slurm."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import submit_job


class JobDependencyTests(unittest.TestCase):
    @staticmethod
    def predecessor(**changes):
        return {'stage': 'existing', 'job_name': 'p4_existing', 'job_id': '123',
                'status': 'SUBMITTED', 'cpu_only': False, 'partition': 'i64m1tga40u',
                'request_id': 'prior', 'cost_reserved_cny': '0.08',
                'cost_actual_cny': None, **changes}

    @staticmethod
    def current(**changes):
        return {'job_id': '123', 'job_name': 'p4_existing', 'state': 'PENDING',
                'partition': 'i64m1tga40u', **changes}

    def validate(self, record=None, current=None, extra=(), identifier='123', **options):
        ledger = {'jobs': [record or self.predecessor(), *extra]}
        return submit_job.validate_afterany(identifier, ledger,
            [current or self.current()], **options)

    def test_pending_and_running_gpu_tails_are_accepted(self):
        for state in ['PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED']:
            with self.subTest(state=state):
                self.assertEqual(self.validate(current=self.current(state=state)), '123')
        self.assertEqual(self.validate(record=self.predecessor(partition='debug'),
                         current=self.current(partition='debug')), '123')

    def test_single_positive_numeric_identifier_only(self):
        for value in [None, 123, '', '0', '-1', '123:124', 'afterany:123', '123;echo x', '123_0']:
            with self.subTest(value=value), self.assertRaises(submit_job.Blocked):
                self.validate(identifier=value)

    def test_missing_or_duplicate_ledger_and_live_records_are_rejected(self):
        row, job = self.predecessor(), self.current()
        for records, jobs in [([], [job]), ([row], []), ([row, row], [job]), ([row], [job, job])]:
            with self.subTest(records=len(records), jobs=len(jobs)), self.assertRaises(submit_job.Blocked):
                submit_job.validate_afterany('123', {'jobs': records}, jobs)

    def test_terminal_uncertain_or_unknown_predecessor_is_rejected(self):
        for state in submit_job.TERMINAL | submit_job.UNCERTAIN | {'UNKNOWN', ''}:
            with self.subTest(state=state), self.assertRaises(submit_job.Blocked):
                self.validate(record=self.predecessor(status=state))
        for state in ['COMPLETED', 'FAILED', 'UNKNOWN', '']:
            with self.subTest(live_state=state), self.assertRaises(submit_job.Blocked):
                self.validate(current=self.current(state=state))

    def test_cpu_unknown_resources_and_identity_mismatch_are_rejected(self):
        cases = [({'cpu_only': True}, {}), ({'cpu_only': None}, {}),
                 ({'partition': 'i64m512u'}, {'partition': 'i64m512u'}),
                 ({}, {'partition': 'debug'}), ({}, {'job_name': 'other_project'}),
                 ({'job_name': None}, {'job_name': None})]
        for record, current in cases:
            with self.subTest(record=record, current=current), self.assertRaises(submit_job.Blocked):
                self.validate(record=self.predecessor(**record), current=self.current(**current))
        with self.assertRaises(submit_job.Blocked):
            self.validate(cpu_only=True)

    def test_existing_child_always_prevents_fanout(self):
        for status in ['SUBMITTING', 'UNKNOWN_SUBMISSION', 'SUBMITTED', 'COMPLETED', 'FAILED']:
            with self.subTest(status=status), self.assertRaises(submit_job.Blocked) as caught:
                self.validate(extra=[{'afterany_job_id': '123', 'status': status}])
            self.assertEqual(caught.exception.payload['reason'], 'AFTERANY_PREDECESSOR_ALREADY_HAS_CHILD')

    def exercise_main(self, *, dependency=True, dry_run=False, unknown=False,
                      extra_rows=(), cap=10, stage='next'):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'configs').mkdir()
            (root / 'configs/budget.json').write_text(json.dumps({'enabled': True, 'max_total_cny': cap}))
            ledger = {'version': 1, 'jobs': [self.predecessor(), *deepcopy(extra_rows)]}
            saved, commands, lock_state = [], [], {'held': False}

            @contextmanager
            def lock(_path):
                self.assertFalse(lock_state['held'])
                lock_state['held'] = True
                try:
                    yield
                finally:
                    lock_state['held'] = False

            def save(_path, value):
                self.assertTrue(lock_state['held'])
                saved.append(deepcopy(value))

            def query(command):
                self.assertTrue(lock_state['held'])
                if command[0] == 'sacctmgr':
                    return '8|\n'
                if command[0] == 'sinfo':
                    return 'node|idle|gpu:a40:4\n'
                self.fail(f'Unexpected external command: {command}')

            def slurm(command, **_kwargs):
                self.assertTrue(lock_state['held'])
                self.assertEqual(saved[-1]['jobs'][-1]['status'], 'SUBMITTING')
                self.assertEqual(saved[-1]['jobs'][-1]['cost_reserved_cny'], '0.58')
                if dependency:
                    self.assertEqual(saved[-1]['jobs'][-1]['afterany_job_id'], '123')
                commands.append(command)
                return SimpleNamespace(returncode=0, stdout='' if unknown else '456\n', stderr='')

            arguments = ['--stage', stage, '--paid', '--time', '01:00:00', '--queue-wait-minutes', '1440']
            if dependency:
                arguments += ['--afterany', '123']
            if dry_run:
                arguments += ['--dry-run']
            arguments += ['--', 'python', 'run.py']
            output = io.StringIO()
            with patch.object(submit_job, 'ROOT', root), \
                    patch.object(submit_job, 'ledger_lock', lock), \
                    patch.object(submit_job, 'read_ledger', return_value=ledger), \
                    patch.object(submit_job, 'save_ledger', save), \
                    patch.object(submit_job, 'current_jobs', return_value=[self.current()]), \
                    patch.object(submit_job, 'reconcile', return_value=[]), \
                    patch.object(submit_job, 'storage_preflight', return_value={}), \
                    patch.object(submit_job, 'query', query), \
                    patch.object(submit_job, 'slurm', slurm), redirect_stdout(output):
                result = submit_job.main(arguments)
            return result, json.loads(output.getvalue()), ledger, saved, commands

    def test_dependency_is_reserved_durably_before_submission(self):
        result, output, ledger, _saved, commands = self.exercise_main()
        self.assertEqual(result, 0)
        self.assertIn('--dependency=afterany:123', commands[0])
        self.assertEqual(ledger['jobs'][-1]['afterany_job_id'], '123')
        self.assertEqual(output['forecast']['dependency']['type'], 'afterany')
        self.assertIn('Absolute from submission', output['forecast']['dependency']['queue_deadline'])
        self.assertEqual(output['forecast']['queue_wait']['latest_start_allowance_minutes'], 1440)
        self.assertEqual(ledger['jobs'][-1]['command'], ['python', 'run.py'])

    def test_default_has_no_dependency_or_changed_payload(self):
        result, output, ledger, _saved, commands = self.exercise_main(dependency=False)
        self.assertEqual(result, 0)
        self.assertFalse(any(item.startswith('--dependency=') for item in commands[0]))
        self.assertNotIn('afterany_job_id', ledger['jobs'][-1])
        self.assertNotIn('dependency', output['forecast'])

    def test_dry_run_validates_without_reservation_or_submission(self):
        result, output, ledger, saved, commands = self.exercise_main(dry_run=True)
        self.assertEqual(result, 0)
        self.assertEqual(output['status'], 'DRY_RUN')
        self.assertEqual(len(ledger['jobs']), 1)
        self.assertEqual((saved, commands), ([], []))

    def test_unknown_submission_keeps_dependency_and_blocks_tail(self):
        result, output, ledger, _saved, commands = self.exercise_main(unknown=True)
        self.assertEqual(result, 4)
        self.assertEqual(output['status'], 'UNKNOWN_SUBMISSION')
        self.assertEqual(len(commands), 1)
        self.assertEqual(ledger['jobs'][-1]['cost_reserved_cny'], '0.58')
        with self.assertRaises(submit_job.Blocked):
            submit_job.validate_afterany('123', ledger, [self.current()])

    def test_tail_race_budget_and_duplicate_gates_prevent_submission(self):
        result, output, _ledger, _saved, commands = self.exercise_main(extra_rows=[
            {'stage': 'child', 'status': 'SUBMITTING', 'afterany_job_id': '123',
             'cost_reserved_cny': '0.58'}])
        self.assertEqual(result, 3)
        self.assertEqual(output['reason'], 'AFTERANY_PREDECESSOR_ALREADY_HAS_CHILD')
        self.assertEqual(commands, [])
        result, output, _ledger, _saved, commands = self.exercise_main(cap=0.10)
        self.assertEqual((result, output['reason'], commands), (3, 'BUDGET_EXCEEDED', []))
        result, output, _ledger, _saved, commands = self.exercise_main(stage='existing')
        self.assertEqual((result, output['reason'], commands), (3, 'STAGE_ALREADY_ACTIVE_OR_UNRESOLVED', []))


if __name__ == '__main__':
    unittest.main()
