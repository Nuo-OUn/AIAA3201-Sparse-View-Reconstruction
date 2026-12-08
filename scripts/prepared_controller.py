"""Bounded prepared-suite execution using the existing shared ledger and limits."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json
from scripts import controller
from scripts.prepared_suite import CONFIG, PLAN, execution_guard, verify_plan


def is_evaluation(stage):
    arguments = stage['command']
    return (stage['name'].startswith(('eval_', 'test_', 'smoke_eval_'))
            or any(word in arguments for word in ('evaluate', 'evaluate-pair', 'compare', 'p4.evaluate')))


def forecast(stage, ledger):
    if stage.get('part') == 'part1':
        return ORIGINAL_FORECAST(stage, ledger)
    history = [row['elapsed_seconds'] for row in ledger['jobs']
               if row['stage'] == stage['name'] and row['status'] == 'COMPLETED'
               and row.get('elapsed_seconds', 0) > 0]
    hours, minutes, seconds = map(int, stage['time'].split(':'))
    return {'basis': 'Unmeasured workload; walltime is a hard limit, not a runtime prediction.',
            'queue_wait': 'Unknown; each GPU allocation queues separately.',
            'stage': stage['name'], 'walltime_limit_minutes': hours * 60 + minutes + seconds / 60,
            'historical_same_stage_seconds': history,
            'evaluation_groups': stage.get('evaluation_groups',
                ['validation and final test are separate stages in the prepared graph']),
            'export_summary': 'Artifact export is included in each command; cross-run summary is a CPU stage.',
            'total_to_validated_results': 'Unknown until successful smoke runtime and queue wait are measured.'}


ORIGINAL_FORECAST = controller.stage_forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Required; the default never submits jobs')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Use prepared_suite.py for read-only checks; --execute is required to submit jobs')
    plan = load_json(ROOT / PLAN)
    execution_guard(plan)
    controls = load_json(ROOT / CONFIG)
    if controls['max_gpu_jobs'] != 2 or not 0 < controls['controller_max_hours'] <= 23.5:
        raise ValueError('Unsupported controller resource limits')
    controller.stage_forecast = forecast
    ordered_plan = {**plan, 'stages': sorted(plan['stages'], key=lambda stage: not is_evaluation(stage))}
    stop = time.monotonic() + controls['controller_max_hours'] * 3600
    while True:
        try:
            verify_plan(plan)
            state = controller.tick(ordered_plan)
            state['plan'] = PLAN
            state['parts'] = plan['parts']
        except Exception as exc:
            state = {'status': 'PREPARED_CONTROLLER_BLOCKED', 'reason': str(exc)}
        atomic_json(ROOT / 'logs/prepared_controller_status.json', state)
        print(state, flush=True)
        outcomes = state.get('stages', {})
        if outcomes and all(value == 'COMPLETE' for value in outcomes.values()):
            return
        if (args.once or time.monotonic() >= stop or state['status'] in
                ['PREPARED_CONTROLLER_BLOCKED', 'BLOCKED_NO_RUNNABLE_STAGES', 'BLOCKED_ACCOUNTING']):
            return
        time.sleep(max(30, controls['controller_poll_seconds']))


if __name__ == '__main__':
    main()
