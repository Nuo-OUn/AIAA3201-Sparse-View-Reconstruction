"""Bounded CPU coordinator. It never changes experimental parameters on failure."""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256

TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL',
            'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}


def artifact_ready(spec):
    path = ROOT / spec['path']
    if not path.is_file():
        return False
    if 'field' in spec:
        try:
            return load_json(path).get(spec['field']) == spec['value']
        except (ValueError, OSError):
            return False
    return True


def execution_policy(plan):
    """Reload operational settings for the fixed Part 1 controller only."""
    path = ROOT / 'configs/execution.json'
    if 'parts' in plan or not path.exists():
        return None
    policy = load_json(path)
    if (policy.get('version') != 1 or policy.get('scope') != 'part1'
            or type(policy.get('prefer_debug_gpu')) is not bool
            or type(policy.get('allow_paid_gpu_fallback')) is not bool
            or policy.get('gpu_training_walltime') != '00:25:00'
            or type(policy.get('gpu_training_max_seconds')) is not int
            or not 1 <= policy['gpu_training_max_seconds'] <= 1200
            or type(policy.get('max_training_attempts')) is not int
            or not 1 <= policy['max_training_attempts'] <= 4):
        raise ValueError('Unsupported Part 1 execution policy')
    return {**policy, 'sha256': sha256(path)}


def effective_stage(stage, policy):
    """Change allocation/continuation limits, never scientific run settings."""
    if not policy or stage.get('cpu_only'):
        return stage
    result = {**stage, 'command': list(stage['command']),
              'prefer_debug': policy['prefer_debug_gpu'],
              'allow_paid_gpu_fallback': policy['allow_paid_gpu_fallback']}
    if stage['name'].startswith('train_') and 'scripts/train_stage.py' in stage['command']:
        if result['command'].count('--max-seconds') != 1:
            raise ValueError('Training continuation requires exactly one --max-seconds')
        index = result['command'].index('--max-seconds') + 1
        if index >= len(result['command']):
            raise ValueError('Missing training --max-seconds value')
        result['_original_command'] = stage['command']
        result['command'][index] = str(policy['gpu_training_max_seconds'])
        result['time'] = policy['gpu_training_walltime']
        result['max_attempts'] = policy['max_training_attempts']
    return result


def queue_only_expiry(record, stage):
    """Recognize only an accounted, zero-runtime expiry of this exact command."""
    if (record.get('status') != 'DEADLINE'
            or record.get('scheduler_state') != 'DEADLINE'
            or record.get('command') not in [stage['command'], stage.get('_original_command', stage['command'])]
            or type(record.get('elapsed_seconds')) is not int
            or record['elapsed_seconds'] != 0
            or not isinstance(record.get('reconciled_at'), str)
            or not record['reconciled_at'].strip()):
        return False
    actual = record.get('cost_actual_cny')
    if type(actual) not in (str, int, float):
        return False
    try:
        actual = Decimal(str(actual))
        return actual.is_finite() and actual == 0
    except InvalidOperation:
        return False


def retry_allowed(stage, attempts, max_queue_retries):
    # The default keeps existing plans' attempt accounting unchanged. A plan
    # may grant a separate, finite allowance for jobs that never executed.
    queue, execution = [], []
    for record in attempts:
        target = queue if max_queue_retries and queue_only_expiry(record, stage) else execution
        target.append(record)
    # N queue retries permit resubmission after N expiries; expiry N+1 stops.
    if len(queue) > max_queue_retries:
        return False
    if len(execution) >= stage.get('max_attempts', 1):
        return False
    # A later queue-only expiry must not hide a failed/uncertain execution.
    return not execution or execution[-1]['status'] in stage.get('retry_statuses', [])


def paused_continuation_ready(stage, attempts):
    """Check published recovery evidence; the trainer verifies checkpoint state."""
    execution = [row for row in attempts if not queue_only_expiry(row, stage)]
    if not stage.get('_original_command') or not execution or execution[-1]['status'] != 'COMPLETED':
        return True
    command = stage['command']
    try:
        output = ROOT / command[command.index('--output') + 1]
        target = int(command[command.index('--iterations') + 1])
        status = load_json(output / 'training_status.json')
        timing = load_json(output / 'checkpoints/latest_timing.json')
        checkpoint = output / 'checkpoints/latest.pth'
        return (status.get('status') == 'paused_at_safe_boundary'
                and type(status.get('iteration')) is int and 0 < status['iteration'] < target
                and status.get('target_iterations') == target
                and timing.get('iteration') == status['iteration']
                and isinstance(timing.get('checkpoint_id'), str) and bool(timing['checkpoint_id'])
                and checkpoint.is_file() and checkpoint.stat().st_size > 0)
    except (ValueError, KeyError, IndexError, OSError, TypeError):
        return False


def stage_forecast(stage, ledger):
    """Separate planning ranges from measured same-stage runtimes and queue time."""
    name = stage['name']
    diagnostic = name.startswith('smoke_')
    evaluation = name.startswith(('eval_', 'test_', 'smoke_eval_'))
    initialization = name.startswith(('init_', 'smoke_init_', 'repair_init_'))
    training = name.startswith(('train_', 'smoke_gs_'))
    compute = ([0.5, 5] if evaluation else
               [1, 3] if diagnostic and training else
               [1, 5] if diagnostic and initialization else
               [5, 120] if initialization and stage.get('cpu_only') else
               [2, 15] if initialization else [15, 45] if training else [1, 15])
    history = [r for r in ledger['jobs'] if r['stage'] == name and r['status'] == 'COMPLETED'
               and r.get('elapsed_seconds', 0) > 0]
    groups = ([{'split': 'validation', 'iteration': 200, 'minutes': [0.5, 5]}] if diagnostic else
              [{'split': 'validation', 'iteration': i, 'minutes': [0.5, 5]}
               for i in (1000, 3000, 7000, 15000, 30000)] +
              [{'split': 'test', 'iteration': 30000, 'minutes': [0.5, 5]}])
    if evaluation:
        cmd = stage['command']
        groups = [{'split': cmd[cmd.index('--split') + 1],
                   'iteration': int(cmd[cmd.index('--iteration') + 1]), 'minutes': compute}]
    elif not (initialization or training):
        groups = []
    downstream_train = ([1, 3] if diagnostic else [15, 45]) if initialization else [0, 0]
    total = [compute[i] + downstream_train[i] + (0 if evaluation else sum(g['minutes'][i] for g in groups))
             + [1, 3][i] for i in (0, 1)]
    return {'basis': 'planning_estimate_not_measured_throughput',
            'queue_wait': 'Unknown; each GPU stage queues independently. No scheduler start prediction yet.',
            'stage_compute_minutes': compute, 'downstream_training_minutes': downstream_train,
            'historical_same_stage_seconds': [r['elapsed_seconds'] for r in history],
            'evaluation_groups': groups, 'export_summary_minutes': [1, 3],
            'serial_compute_to_validated_run_minutes': total,
            'total_to_validated_results': 'Compute range above plus all queue waits; not a completion guarantee.',
            'scope': 'This stage and its run only; already completed downstream groups may be reused.'}


def protocol_binding(plan, custom=False):
    """Bind independent repair graphs to their own immutable scientific config."""
    config = plan.get('protocol_config', 'configs/part1.json')
    expected = plan.get('protocol_config_sha256')
    if custom and ('protocol_config' not in plan or not expected):
        raise ValueError('Custom plans require an explicit protocol config and SHA256')
    path = (ROOT / config).resolve()
    if not path.is_relative_to((ROOT / 'configs').resolve()):
        raise ValueError('Protocol config must remain inside project configs')
    if expected is not None and sha256(path) != expected:
        raise ValueError('Protocol config SHA256 differs from the immutable plan binding')
    return config, load_json(path)


def tick(plan, plan_path='configs/pipeline.json'):
    policy = execution_policy(plan)
    max_queue_retries = plan.get('max_queue_retries', 0)
    if type(max_queue_retries) is not int or max_queue_retries < 0:
        raise ValueError('max_queue_retries must be a nonnegative integer')
    custom = (ROOT / plan_path).resolve() != (ROOT / 'configs/pipeline.json').resolve()
    config_path, config = protocol_binding(plan, custom=custom)
    # Only this known wrapper can submit; it atomically caps all paid reservations.
    reconciled = subprocess.run([sys.executable, str(ROOT / 'scripts/submit_job.py'), '--reconcile'],
                                capture_output=True, text=True, timeout=90)
    if reconciled.returncode:
        return {'status': 'BLOCKED_ACCOUNTING', 'detail': reconciled.stdout[-2000:]}
    ledger = load_json(ROOT / 'logs/budget_ledger.json')
    outcomes, submitted = {}, 0
    active = [r for r in ledger['jobs'] if r['status'] not in TERMINAL]
    gpu_active = sum(not r.get('cpu_only', True) for r in active)
    by_name = {stage['name']: stage for stage in plan['stages']}
    # Prefer ready checkpoint evaluations over allocating the next training run.
    # Read dependency artifacts directly so scheduling order cannot change gates.
    ordered = sorted(plan['stages'], key=lambda s: not s['name'].startswith(('eval_', 'test_', 'smoke_eval_')))
    for source_stage in ordered:
        stage = effective_stage(source_stage, policy)
        name = stage['name']
        if all(artifact_ready(a) for a in stage['outputs']):
            outcomes[name] = 'COMPLETE'
            continue
        attempts = [r for r in ledger['jobs'] if r['stage'] == name]
        if any(r['status'] not in TERMINAL for r in attempts):
            outcomes[name] = 'ACTIVE'
            continue
        if attempts and not retry_allowed(stage, attempts, max_queue_retries):
            outcomes[name] = 'FAILED_REQUIRES_INSPECTION'
            continue
        if not paused_continuation_ready(stage, attempts):
            outcomes[name] = 'FAILED_RECOVERY_REQUIRES_INSPECTION'
            continue
        if not all(artifact_ready(a) for a in stage.get('requires', [])):
            outcomes[name] = 'WAITING_FOR_INPUTS'
            continue
        if any(not all(artifact_ready(a) for a in by_name[dep]['outputs']) for dep in stage.get('depends', [])):
            outcomes[name] = 'WAITING_FOR_DEPENDENCY'
            continue
        if stage.get('formal') and config.get('status') != 'locked':
            outcomes[name] = 'WAITING_FOR_PROTOCOL_LOCK'
            continue
        if len(active) + submitted >= 7 or (not stage.get('cpu_only') and gpu_active >= 2):
            outcomes[name] = 'WAITING_FOR_JOB_SLOT'
            continue
        cmd = [sys.executable, str(ROOT / 'scripts/submit_job.py'), '--stage', name,
               '--time', stage['time'], '--mem', stage.get('mem', '32G'),
               '--cpus', str(stage.get('cpus', 4)), '--queue-wait-minutes', '720']
        if stage.get('cpu_only'):
            cmd += ['--cpu-only']
        # Resource selection is operational. Formal/diagnostic labels and the
        # scientific protocol remain those in the immutable stage graph.
        selected_debug = bool(stage.get('prefer_debug'))
        if stage.get('prefer_debug'):
            result = subprocess.run(cmd + ['--', *stage['command']], capture_output=True, text=True, timeout=100)
            try:
                response = json.loads(result.stdout)
            except ValueError:
                response = {'status': 'UNREADABLE_WRAPPER_RESPONSE'}
            if (stage.get('allow_paid_gpu_fallback', True)
                    and response.get('status') == 'BLOCKED'
                    and response.get('reason', '').startswith('DEBUG_')):
                selected_debug = False
                result = subprocess.run(cmd + ['--paid', '--', *stage['command']], capture_output=True, text=True, timeout=100)
        else:
            result = subprocess.run(cmd + ['--paid', '--', *stage['command']], capture_output=True, text=True, timeout=100)
        try:
            response = json.loads(result.stdout)
        except ValueError:
            response = {'status': 'UNREADABLE_WRAPPER_RESPONSE'}
        outcomes[name] = response
        if response.get('status') in ['SUBMITTED', 'UNKNOWN_SUBMISSION']:
            response['plan'] = str(plan_path)
            response['protocol_config'] = config_path
            response['protocol_config_sha256'] = plan.get('protocol_config_sha256')
            response['forecast'] = stage_forecast(stage, ledger)
            response['forecast'].update({
                'estimated_at_beijing': datetime.now(timezone(timedelta(hours=8))).isoformat(),
                'completion_window_beijing': None,
                'completion_window_reason': 'Queue/dependency waiting is unknown; no reliable calendar completion window.',
                'duration_after_resources_minutes': response['forecast']['stage_compute_minutes'],
                'allocation_walltime': stage['time'],
                'experiment_kind': 'formal_benchmark' if stage.get('formal') else
                                   'diagnostic' if name.startswith('smoke_') else 'preparation',
                'resource_partition': response.get('resources', {}).get('partition') or
                                      ('debug' if selected_debug else 'i64m512u' if stage.get('cpu_only') else 'i64m1tga40u'),
                'effective_command': stage['command'],
                'max_execution_attempts': stage.get('max_attempts', 1),
                'duration_scope': 'Total stage compute across bounded continuations; each allocation may queue separately.'
                                  if stage.get('_original_command') else 'This stage allocation.',
                'per_allocation_training_cutoff_seconds': policy['gpu_training_max_seconds']
                                                         if stage.get('_original_command') else None,
                'execution_policy_sha256': policy['sha256'] if policy else None,
            })
            response['reported_unix'] = time.time()
            atomic_json(ROOT / 'logs/submissions' / (response['request_id'] + '.json'), response)
            submitted += 1
            gpu_active += int(not stage.get('cpu_only'))
        if response.get('status') == 'UNKNOWN_SUBMISSION':
            break
    workers = [r for r in active if str(r.get('job_id')) != os.environ.get('SLURM_JOB_ID')]
    waiting_debug = any(isinstance(value, dict) and value.get('status') == 'BLOCKED'
                        and value.get('reason', '').startswith('DEBUG_') for value in outcomes.values())
    status = ('COMPLETE' if outcomes and all(v == 'COMPLETE' for v in outcomes.values()) and not workers and not submitted else
              'RUNNING' if workers or submitted else
              'WAITING_FOR_RESOURCES' if waiting_debug else 'BLOCKED_NO_RUNNABLE_STAGES')
    return {'status': status, 'stages': outcomes, 'reconciled': json.loads(reconciled.stdout),
            'updated_unix': time.time(), 'plan': str(plan_path),
            'protocol_config': config_path,
            'protocol_config_sha256': plan.get('protocol_config_sha256'),
            'execution_policy_sha256': policy['sha256'] if policy else None}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--max-hours', type=float, default=23.5)
    p.add_argument('--once', action='store_true')
    p.add_argument('--plan', type=Path, default=Path('configs/pipeline.json'))
    p.add_argument('--status-output', type=Path,
                   help='Custom plans default to logs/<plan-stem>_controller_status.json')
    args = p.parse_args(argv)
    plan_path = (ROOT / args.plan).resolve()
    custom = plan_path != (ROOT / 'configs/pipeline.json').resolve()
    default_status = (ROOT / 'logs/controller_status.json').resolve()
    status_output = (ROOT / args.status_output).resolve() if args.status_output else (
        ROOT / 'logs' / (plan_path.stem + '_controller_status.json') if custom else default_status)
    if custom and status_output.resolve() == default_status:
        raise ValueError('Custom plans cannot overwrite the default controller status')
    if not status_output.resolve().is_relative_to((ROOT / 'logs').resolve()):
        raise ValueError('Controller status output must remain inside project logs')
    plan = load_json(plan_path)
    plan_label = plan_path.relative_to(ROOT.resolve()).as_posix() if plan_path.is_relative_to(ROOT.resolve()) else str(plan_path)
    stop = time.monotonic() + args.max_hours * 3600
    last_stages = None
    while True:
        try:
            state = tick(plan, plan_label)
        except Exception as exc:
            state = {'status': 'CONTROLLER_EXCEPTION', 'type': type(exc).__name__, 'error': str(exc)}
        atomic_json(status_output, state)
        print(json.dumps(state, ensure_ascii=False), flush=True)
        stages = state.get('stages', {})
        if not custom and stages != last_stages and (ROOT / 'p4/report.py').is_file():
            subprocess.run([sys.executable, '-m', 'p4.report'], cwd=ROOT, timeout=120, check=False)
            last_stages = stages
        if stages and all(v == 'COMPLETE' for v in stages.values()):
            return
        if args.once or time.monotonic() >= stop or state['status'] in ['CONTROLLER_EXCEPTION', 'BLOCKED_NO_RUNNABLE_STAGES', 'BLOCKED_ACCOUNTING']:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
