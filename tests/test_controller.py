"""Scheduling gates and evaluation priority without contacting Slurm."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import controller


class ControllerTests(unittest.TestCase):
    def run_plan(self, stages, artifacts, jobs=(), execution=None, wrapper_responses=None,
                 command_log=None, **plan_options):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'logs').mkdir()
            (root / 'logs/budget_ledger.json').write_text(json.dumps({'jobs': list(jobs)}))
            (root / 'configs').mkdir()
            (root / 'configs/part1.json').write_text('{"status":"locked"}')
            if execution is not None:
                (root / 'configs/execution.json').write_text(json.dumps(execution))
            for name in artifacts:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                content = artifacts[name] if isinstance(artifacts, dict) else '{}'
                (root / name).write_text(content if isinstance(content, str) else json.dumps(content))
            submitted = []

            def execute(command, **_kwargs):
                if '--reconcile' in command:
                    return SimpleNamespace(returncode=0, stdout='{"status":"RECONCILED"}')
                name = command[command.index('--stage') + 1]
                submitted.append(name)
                if command_log is not None:
                    command_log.append(command)
                if wrapper_responses:
                    return SimpleNamespace(returncode=3, stdout=json.dumps(wrapper_responses.pop(0)))
                return SimpleNamespace(returncode=0, stdout=json.dumps({
                    'status': 'SUBMITTED', 'request_id': name, 'job_id': str(len(submitted))}))

            with patch.object(controller, 'ROOT', root), patch.object(controller.subprocess, 'run', execute):
                result = controller.tick({'stages': stages, **plan_options})
            return submitted, result

    @staticmethod
    def stage(name, output, depends=(), requires=()):
        return {'name': name, 'outputs': [{'path': output}], 'depends': list(depends),
                'requires': [{'path': p} for p in requires], 'time': '00:08:00', 'cpu_only': False,
                'command': ['python', '-m', 'p4.evaluate', '--split', 'validation', '--iteration', '1000']}

    @staticmethod
    def expiry(stage, **overrides):
        return {'stage': stage['name'], 'status': 'DEADLINE', 'scheduler_state': 'DEADLINE',
                'command': stage['command'], 'job_id': '123', 'cpu_only': False,
                'elapsed_seconds': 0, 'cost_actual_cny': '0.00',
                'reconciled_at': '2026-10-06T12:00:00+08:00', **overrides}

    def training_stage(self):
        return {**self.stage('train_next', 'trained.json'), 'max_attempts': 2,
                'retry_statuses': ['TIMEOUT', 'PREEMPTED', 'NODE_FAIL', 'COMPLETED']}

    @staticmethod
    def policy(**changes):
        return {'version': 1, 'scope': 'part1', 'prefer_debug_gpu': True,
                'allow_paid_gpu_fallback': False, 'gpu_training_walltime': '00:25:00',
                'gpu_training_max_seconds': 1200, 'max_training_attempts': 4, **changes}

    def formal_training(self):
        return {**self.training_stage(), 'formal': True, 'time': '01:00:00',
                'command': ['bash', 'scripts/run_python.sh', 'scripts/train_stage.py',
                            '--output', 'runs/train', '--iterations', '30000', '--seed', '2026',
                            '--max-seconds', '3300']}

    @staticmethod
    def recovery_artifacts():
        return {'runs/train/training_status.json': {'status': 'paused_at_safe_boundary',
                                                  'iteration': 12000, 'target_iterations': 30000},
                'runs/train/checkpoints/latest_timing.json': {'iteration': 12000, 'checkpoint_id': 'verified-by-trainer'},
                'runs/train/checkpoints/latest.pth': 'checkpoint-validation-is-the-trainers-responsibility'}

    def test_ready_evaluation_gets_last_gpu_slot_before_new_training(self):
        stages = [self.stage('train_next', 'future.json'), self.stage('eval_ready_1000', 'metrics.json')]
        submitted, result = self.run_plan(stages, [], [
            {'stage': 'train_running', 'status': 'SUBMITTED', 'cpu_only': False, 'job_id': '123'}])
        self.assertEqual(submitted, ['eval_ready_1000'])
        self.assertEqual(result['stages']['train_next'], 'WAITING_FOR_JOB_SLOT')

    def test_complete_grid_is_not_reported_as_running(self):
        submitted, result = self.run_plan([self.stage('done', 'result.json')], ['result.json'])
        self.assertEqual(submitted, [])
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(result['stages'], {'done': 'COMPLETE'})

    def test_empty_plan_is_not_complete(self):
        _, result = self.run_plan([], [])
        self.assertNotEqual(result['status'], 'COMPLETE')

    def test_reordered_evaluation_still_checks_dependency_artifacts(self):
        stages = [self.stage('smoke_gs_vggt', 'trained.json'),
                  self.stage('smoke_eval_vggt', 'metrics.json', ['smoke_gs_vggt'], ['weights.json'])]
        submitted, _ = self.run_plan(stages, ['trained.json', 'weights.json'])
        self.assertEqual(submitted, ['smoke_eval_vggt'])
        submitted, result = self.run_plan(stages, ['weights.json'])
        self.assertEqual(submitted, ['smoke_gs_vggt'])
        self.assertEqual(result['stages']['smoke_eval_vggt'], 'WAITING_FOR_DEPENDENCY')

    def test_two_queue_resubmissions_then_stop(self):
        stage = self.training_stage()
        for count, expected in [(1, ['train_next']), (2, ['train_next']), (3, [])]:
            with self.subTest(queue_expiries=count):
                jobs = [self.expiry(stage, job_id=str(123 + i)) for i in range(count)]
                submitted, result = self.run_plan([stage], [], jobs, max_queue_retries=2)
                self.assertEqual(submitted, expected)
                if not expected:
                    self.assertEqual(result['stages']['train_next'], 'FAILED_REQUIRES_INSPECTION')

    def test_queue_allowance_is_opt_in(self):
        stage = self.training_stage()
        submitted, result = self.run_plan([stage], [], [self.expiry(stage)])
        self.assertEqual(submitted, [])
        self.assertEqual(result['stages']['train_next'], 'FAILED_REQUIRES_INSPECTION')

    def test_queue_expiries_do_not_consume_runtime_attempts(self):
        stage = self.training_stage()
        runtime = self.expiry(stage, status='TIMEOUT', scheduler_state='TIMEOUT',
                              elapsed_seconds=3600, cost_actual_cny='0.58')
        submitted, _ = self.run_plan([stage], [], [self.expiry(stage), runtime,
                                    self.expiry(stage, job_id='125')], max_queue_retries=2)
        self.assertEqual(submitted, ['train_next'])
        submitted, result = self.run_plan([stage], [], [runtime, runtime,
                                         self.expiry(stage)], max_queue_retries=2)
        self.assertEqual(submitted, [])
        self.assertEqual(result['stages']['train_next'], 'FAILED_REQUIRES_INSPECTION')

    def test_later_queue_expiry_cannot_hide_runtime_failure(self):
        stage = self.training_stage()
        for state in ['FAILED', 'OUT_OF_MEMORY', 'CANCELLED']:
            with self.subTest(state=state):
                failure = self.expiry(stage, status=state, scheduler_state=state,
                                      elapsed_seconds=120, cost_actual_cny='0.03')
                submitted, _ = self.run_plan([stage], [], [failure, self.expiry(stage)],
                                            max_queue_retries=2)
                self.assertEqual(submitted, [])

    def test_uncertain_or_nonzero_accounting_is_not_exempt(self):
        stage = self.training_stage()
        changes = [
            {'elapsed_seconds': None}, {'elapsed_seconds': '0'}, {'elapsed_seconds': False},
            {'elapsed_seconds': 0.0}, {'elapsed_seconds': 1}, {'cost_actual_cny': None},
            {'cost_actual_cny': False}, {'cost_actual_cny': '0.01'}, {'cost_actual_cny': 'NaN'},
            {'cost_actual_cny': 'not-a-number'}, {'scheduler_state': 'UNKNOWN'},
            {'reconciled_at': None}, {'reconciled_at': ''}, {'command': ['different-command']},
        ]
        for fields in changes:
            with self.subTest(fields=fields):
                submitted, _ = self.run_plan([stage], [], [self.expiry(stage, **fields),
                                            self.expiry(stage)], max_queue_retries=2)
                self.assertEqual(submitted, [])
        for field in ['elapsed_seconds', 'cost_actual_cny', 'scheduler_state', 'reconciled_at', 'command']:
            with self.subTest(missing=field):
                row = self.expiry(stage)
                row.pop(field)
                submitted, _ = self.run_plan([stage], [], [row, self.expiry(stage)], max_queue_retries=2)
                self.assertEqual(submitted, [])

    def test_active_attempt_prevents_duplicate_submission(self):
        stage = self.training_stage()
        for state in ['SUBMITTED', 'RUNNING', 'PENDING', 'UNKNOWN_SUBMISSION']:
            with self.subTest(state=state):
                active = self.expiry(stage, status=state, scheduler_state=state,
                                     command=['even-a-different-command'])
                submitted, result = self.run_plan([stage], [], [self.expiry(stage), active],
                                                 max_queue_retries=2)
                self.assertEqual(submitted, [])
                self.assertEqual(result['stages']['train_next'], 'ACTIVE')

    def test_new_queue_retry_is_active_on_next_tick(self):
        stage = self.training_stage()
        expired = self.expiry(stage)
        submitted, _ = self.run_plan([stage], [], [expired], max_queue_retries=2)
        self.assertEqual(submitted, ['train_next'])
        submitted, result = self.run_plan([stage], [], [expired, self.expiry(stage, status='SUBMITTED')],
                                         max_queue_retries=2)
        self.assertEqual(submitted, [])
        self.assertEqual(result['stages']['train_next'], 'ACTIVE')

    def test_ready_output_is_not_rerun_after_queue_expiry(self):
        stage = self.training_stage()
        submitted, result = self.run_plan([stage], ['trained.json'], [self.expiry(stage)],
                                         max_queue_retries=2)
        self.assertEqual(submitted, [])
        self.assertEqual(result['stages']['train_next'], 'COMPLETE')

    def test_queue_retry_still_requires_inputs_and_gpu_slot(self):
        stage = {**self.training_stage(), 'requires': [{'path': 'input.json'}]}
        submitted, result = self.run_plan([stage], [], [self.expiry(stage)], max_queue_retries=2)
        self.assertEqual(submitted, [])
        self.assertEqual(result['stages']['train_next'], 'WAITING_FOR_INPUTS')
        jobs = [self.expiry(stage), *[
            {'stage': f'other_{i}', 'status': 'SUBMITTED', 'cpu_only': False, 'job_id': str(i)}
            for i in range(2)]]
        submitted, result = self.run_plan([stage], ['input.json'], jobs, max_queue_retries=2)
        self.assertEqual(submitted, [])
        self.assertEqual(result['stages']['train_next'], 'WAITING_FOR_JOB_SLOT')

    def test_invalid_queue_allowance_fails_before_reconciliation(self):
        for value in [-1, True, 2.0, '2', None]:
            with self.subTest(value=value), patch.object(controller.subprocess, 'run') as run:
                with self.assertRaises(ValueError):
                    controller.tick({'stages': [], 'max_queue_retries': value})
                run.assert_not_called()

    def test_effective_training_changes_only_operational_limits(self):
        source = self.formal_training()
        before = json.loads(json.dumps(source))
        actual = controller.effective_stage(source, self.policy())
        self.assertEqual(source, before)
        self.assertEqual(actual['command'][:-1], source['command'][:-1])
        self.assertEqual(actual['command'][-1], '1200')
        self.assertEqual(actual['time'], '00:25:00')
        self.assertEqual(actual['max_attempts'], 4)
        self.assertTrue(actual['formal'])
        self.assertEqual(actual['retry_statuses'], source['retry_statuses'])
        cpu = {**source, 'cpu_only': True}
        self.assertIs(controller.effective_stage(cpu, self.policy()), cpu)

    def test_formal_debug_submission_records_actual_resource_and_bounded_limits(self):
        commands = []
        submitted, result = self.run_plan([self.formal_training()], [], execution=self.policy(),
                                         command_log=commands)
        self.assertEqual(submitted, ['train_next'])
        self.assertNotIn('--paid', commands[0])
        self.assertEqual(commands[0][commands[0].index('--time') + 1], '00:25:00')
        self.assertEqual(commands[0][commands[0].index('--max-seconds') + 1], '1200')
        forecast = result['stages']['train_next']['forecast']
        self.assertEqual(forecast['resource_partition'], 'debug')
        self.assertEqual(forecast['experiment_kind'], 'formal_benchmark')
        self.assertEqual(forecast['max_execution_attempts'], 4)
        self.assertTrue(forecast['estimated_at_beijing'].endswith('+08:00'))
        self.assertIsNone(forecast['completion_window_beijing'])
        self.assertEqual(len(forecast['execution_policy_sha256']), 64)

    def test_debug_unavailable_waits_without_paid_fallback(self):
        commands = []
        _, result = self.run_plan([self.formal_training()], [], execution=self.policy(),
            wrapper_responses=[{'status': 'BLOCKED', 'reason': 'DEBUG_A40_UNAVAILABLE'}], command_log=commands)
        self.assertEqual(len(commands), 1)
        self.assertNotIn('--paid', commands[0])
        self.assertEqual(result['status'], 'WAITING_FOR_RESOURCES')

    def test_paid_fallback_requires_explicit_policy_opt_in(self):
        commands = []
        _, result = self.run_plan([self.formal_training()], [],
            execution=self.policy(allow_paid_gpu_fallback=True),
            wrapper_responses=[{'status': 'BLOCKED', 'reason': 'DEBUG_A40_UNAVAILABLE'}], command_log=commands)
        self.assertEqual(len(commands), 2)
        self.assertNotIn('--paid', commands[0])
        self.assertIn('--paid', commands[1])
        self.assertEqual(result['stages']['train_next']['forecast']['resource_partition'], 'i64m1tga40u')

    def test_original_and_effective_expiries_share_one_bounded_queue_allowance(self):
        stage = self.formal_training()
        effective = controller.effective_stage(stage, self.policy())
        rows = [self.expiry(stage), self.expiry(effective, job_id='124')]
        submitted, _ = self.run_plan([stage], [], rows, execution=self.policy(), max_queue_retries=2)
        self.assertEqual(submitted, ['train_next'])
        submitted, _ = self.run_plan([stage], [], rows + [self.expiry(effective, job_id='125')],
                                    execution=self.policy(), max_queue_retries=2)
        self.assertEqual(submitted, [])
        changed = {**effective, 'command': [*effective['command'], '--seed', '7']}
        submitted, _ = self.run_plan([stage], [], [self.expiry(changed)],
                                    execution=self.policy(), max_queue_retries=2)
        self.assertEqual(submitted, [])

    def test_training_continuation_stops_after_four_attempts_and_never_retries_failure(self):
        stage = self.formal_training()
        completed = self.expiry(stage, status='COMPLETED', scheduler_state='COMPLETED',
                                elapsed_seconds=1200, cost_actual_cny='0.00')
        submitted, _ = self.run_plan([stage], self.recovery_artifacts(), [completed] * 3, execution=self.policy())
        self.assertEqual(submitted, ['train_next'])
        submitted, _ = self.run_plan([stage], [], [completed] * 4, execution=self.policy())
        self.assertEqual(submitted, [])
        for status in ['FAILED', 'OUT_OF_MEMORY', 'CANCELLED']:
            with self.subTest(status=status):
                failure = {**completed, 'status': status, 'scheduler_state': status}
                submitted, _ = self.run_plan([stage], [], [failure], execution=self.policy())
                self.assertEqual(submitted, [])

    def test_cpu_and_prepared_suite_keep_existing_resource_choices(self):
        commands = []
        cpu = {**self.stage('init_cpu', 'init.json'), 'cpu_only': True}
        self.run_plan([cpu], [], execution=self.policy(), command_log=commands)
        self.assertIn('--paid', commands[0])
        self.assertIn('--cpu-only', commands[0])
        commands.clear()
        _, result = self.run_plan([self.formal_training()], [], execution=self.policy(),
                                 command_log=commands, parts=['part1', 'part2'])
        self.assertIn('--paid', commands[0])
        self.assertEqual(commands[0][-1], '3300')
        self.assertIsNone(result['execution_policy_sha256'])

    def test_execution_policy_reloads_and_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(controller, 'ROOT', Path(tmp)):
            config = Path(tmp) / 'configs/execution.json'
            config.parent.mkdir()
            config.write_text(json.dumps(self.policy()))
            first = controller.execution_policy({})
            config.write_text(json.dumps(self.policy(prefer_debug_gpu=False)))
            second = controller.execution_policy({})
            self.assertTrue(first['prefer_debug_gpu'])
            self.assertFalse(second['prefer_debug_gpu'])
            self.assertNotEqual(first['sha256'], second['sha256'])
            for fields in [{'max_training_attempts': 5}, {'max_training_attempts': True},
                           {'gpu_training_max_seconds': 1500}, {'allow_paid_gpu_fallback': 'false'},
                           {'scope': 'all'}, {'gpu_training_walltime': '01:00:00'}]:
                with self.subTest(fields=fields):
                    config.write_text(json.dumps(self.policy(**fields)))
                    with self.assertRaises(ValueError):
                        controller.execution_policy({})

    def test_missing_input_or_unsafe_failure_still_blocks_controller(self):
        stage = {**self.formal_training(), 'requires': [{'path': 'missing.json'}]}
        _, result = self.run_plan([stage], [], execution=self.policy())
        self.assertEqual(result['status'], 'BLOCKED_NO_RUNNABLE_STAGES')

    def test_completed_training_requires_consistent_paused_recovery_evidence(self):
        stage = self.formal_training()
        attempt = self.expiry(stage, status='COMPLETED', scheduler_state='COMPLETED', elapsed_seconds=1200)
        good = self.recovery_artifacts()
        for missing in good:
            with self.subTest(missing=missing):
                files = {name: value for name, value in good.items() if name != missing}
                submitted, result = self.run_plan([stage], files, [attempt], execution=self.policy())
                self.assertEqual(submitted, [])
                self.assertEqual(result['stages']['train_next'], 'FAILED_RECOVERY_REQUIRES_INSPECTION')
        good['runs/train/checkpoints/latest_timing.json']['iteration'] = 11000
        submitted, _ = self.run_plan([stage], good, [attempt], execution=self.policy())
        self.assertEqual(submitted, [])
        failure = self.expiry(stage, status='FAILED', scheduler_state='FAILED', elapsed_seconds=1)
        _, result = self.run_plan([stage], [], [failure], execution=self.policy())
        self.assertEqual(result['stages']['train_next'], 'FAILED_REQUIRES_INSPECTION')
        self.assertEqual(result['status'], 'BLOCKED_NO_RUNNABLE_STAGES')

    def test_custom_protocol_hash_mismatch_fails_before_any_submission(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(controller, 'ROOT', Path(tmp)):
            path = Path(tmp) / 'configs/repair.json'
            path.parent.mkdir()
            path.write_text('{"status":"locked"}')
            plan = {'stages': [], 'protocol_config': 'configs/repair.json',
                    'protocol_config_sha256': controller.sha256(path)}
            self.assertEqual(controller.protocol_binding(plan, custom=True)[1]['status'], 'locked')
            path.write_text('{"status":"draft"}')
            with patch.object(controller.subprocess, 'run') as run:
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    controller.tick(plan, 'configs/repair_pipeline.json')
                run.assert_not_called()
                with self.assertRaisesRegex(ValueError, 'explicit protocol'):
                    controller.tick({'stages': []}, 'configs/repair_pipeline.json')
                run.assert_not_called()

    def test_formal_repair_uses_its_own_protocol_lock(self):
        config = '{"status":"draft"}'
        import hashlib
        submitted, result = self.run_plan([self.formal_training()],
            {'configs/repair.json': config}, execution=self.policy(),
            protocol_config='configs/repair.json',
            protocol_config_sha256=hashlib.sha256(config.encode()).hexdigest())
        self.assertEqual(submitted, [])
        self.assertEqual(result['stages']['train_next'], 'WAITING_FOR_PROTOCOL_LOCK')

    def test_custom_main_isolates_status_and_never_runs_baseline_report(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(controller, 'ROOT', Path(tmp)):
            root = Path(tmp)
            (root / 'configs').mkdir()
            (root / 'configs/repair_pipeline.json').write_text('{"stages":[]}')
            (root / 'p4').mkdir()
            (root / 'p4/report.py').write_text('')
            (root / 'logs').mkdir()
            baseline = root / 'logs/controller_status.json'
            baseline.write_text('{"original":"preserved"}')
            state = {'status': 'COMPLETE', 'stages': {'repair': 'COMPLETE'}}
            with patch.object(controller, 'tick', return_value=state) as tick, \
                    patch.object(controller.subprocess, 'run') as run, patch('builtins.print'):
                controller.main(['--plan', 'configs/repair_pipeline.json', '--once'])
                tick.assert_called_once_with({'stages': []}, 'configs/repair_pipeline.json')
                run.assert_not_called()
            self.assertEqual(json.loads(baseline.read_text()), {'original': 'preserved'})
            self.assertEqual(json.loads((root / 'logs/repair_pipeline_controller_status.json').read_text()), state)
            with self.assertRaisesRegex(ValueError, 'cannot overwrite'):
                controller.main(['--plan', 'configs/repair_pipeline.json', '--status-output',
                                 'logs/controller_status.json', '--once'])

    def test_repair_graph_has_complete_disjoint_runs_and_pinned_config(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / 'configs/repair_pipeline.json').read_text())
        config = json.loads((root / plan['protocol_config']).read_text())
        self.assertEqual(plan['protocol_config_sha256'], controller.sha256(root / plan['protocol_config']))
        self.assertEqual(plan['protocol_config_sha256'],
                         'e5599a84c3aeef67c02847fede0cb2c54570f9b9014dc95f49b1aeef76b6d378')
        self.assertEqual(len(plan['stages']), 24)
        names = {stage['name'] for stage in plan['stages']}
        self.assertEqual(len(names), 24)
        init_names = {'repair_init_re10k_20261007', 'repair_init_waymo_20261007',
                      'repair_init_dl3dv_20261007'}
        self.assertTrue(init_names <= names)
        by_scene = {scene: [] for scene in config['scenes']}
        for stage in plan['stages']:
            self.assertTrue(set(stage['depends']) <= names)
            self.assertTrue(stage['formal'])
            self.assertNotIn('--diagnostic', stage['command'])
            for artifact in stage['outputs']:
                self.assertTrue(artifact['path'].startswith('runs/part1_simple_pinhole/'))
                self.assertEqual((artifact['field'], artifact['value']), ('status', 'complete'))
            self.assertNotIn('runs/part1/', json.dumps(stage))
            for scene in by_scene:
                if f'runs/part1_simple_pinhole/{scene}/' in json.dumps(stage):
                    by_scene[scene].append(stage)
            if stage['name'] in init_names:
                self.assertEqual(stage['command'][stage['command'].index('--config') + 1], plan['protocol_config'])
            else:
                effective = controller.effective_stage(stage, self.policy())
                self.assertTrue(effective['prefer_debug'])
                self.assertFalse(effective['allow_paid_gpu_fallback'])
                if stage['name'].startswith('train_'):
                    self.assertEqual(effective['max_attempts'], 4)
                    self.assertEqual(effective['command'][effective['command'].index('--iterations') + 1], '30000')
                    self.assertEqual(effective['command'][effective['command'].index('--max-seconds') + 1], '1200')
                    self.assertEqual(len(stage['depends']), 1)
                    self.assertIn(stage['depends'][0], init_names)
        for stages in by_scene.values():
            self.assertEqual(len(stages), 8)
            evaluations = [s for s in stages if 'p4.evaluate' in s['command']]
            self.assertEqual(len(evaluations), 6)
            pairs = {(s['command'][s['command'].index('--split') + 1],
                      int(s['command'][s['command'].index('--iteration') + 1])) for s in evaluations}
            self.assertEqual(pairs, {('validation', i) for i in config['snapshot_iterations']} | {('test', 30000)})


if __name__ == '__main__':
    unittest.main()
