"""Fail-closed preparation gates; these tests never contact Slurm."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from p4.common import atomic_json, sha256
from scripts.prepared_suite import graph_validate, other_controllers, readiness, verify_plan


def stage(name, output, *, requires=(), depends=()):
    return {'name': name, 'command': ['python', 'experiment.py'],
            'outputs': [{'path': output}], 'requires': [{'path': p} for p in requires],
            'depends': list(depends), 'time': '00:15:00', 'cpu_only': False}


class PreparedSuiteTests(unittest.TestCase):
    def test_reject_omega_even_as_hidden_input(self):
        with self.assertRaises(ValueError):
            graph_validate([stage('neutral', 'done.json', requires=['weights/vggt_omega/verified.json'])])

    def test_reject_missing_dependency_cycle_and_formal_debug(self):
        cases = [[stage('a', 'a.json', depends=['b'])],
                 [stage('a', 'a.json', depends=['b']), stage('b', 'b.json', depends=['a'])],
                 [{**stage('a', 'a.json'), 'formal': True, 'prefer_debug': True}]]
        for stages in cases:
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                graph_validate(stages)

    def test_missing_external_weights_differ_from_future_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atomic_json(root / 'configs/prepared_suite.json', {'paid_extensions_authorized': False})
            stages = [stage('train', 'checkpoint.json', requires=['weights.json']),
                      stage('eval', 'metrics.json', requires=['checkpoint.json'])]
            plan = {'parts': ['part2'], 'source_sha256': {}, 'stages': stages}
            result = readiness(plan, root)
            self.assertEqual(result['stages']['train'], 'BLOCKED_EXTERNAL_INPUTS')
            self.assertEqual(result['stages']['eval'], 'WAITING_FOR_PREDECESSOR')
            self.assertFalse(result['paid_extensions_authorized'])

    def test_source_change_rejects_stale_prepared_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'runner.py'
            path.write_text('original')
            plan = {'stages': [stage('run', 'done.json')], 'source_sha256': {'runner.py': sha256(path)}}
            verify_plan(plan, root)
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'changed since preparation'):
                verify_plan(plan, root)

    def test_preparation_flag_also_gates_part1_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atomic_json(root / 'configs/prepared_suite.json', {'paid_extensions_authorized': False})
            plan = {'parts': ['part1'], 'extensions': True, 'source_sha256': {},
                    'stages': [stage('extension', 'done.json')]}
            self.assertFalse(readiness(plan, root)['paid_extensions_authorized'])
            plan['extensions'] = False
            self.assertTrue(readiness(plan, root)['paid_extensions_authorized'])

    def test_existing_controller_is_not_duplicated(self):
        jobs = [{'job_id': '1', 'job_name': 'p4_controller_existing'},
                {'job_id': '2', 'job_name': 'p4_prepared_controller'},
                {'job_id': '3', 'job_name': 'unrelated_job'}]
        self.assertEqual([job['job_id'] for job in other_controllers(jobs, own_id='2')], ['1'])


if __name__ == '__main__':
    unittest.main()
