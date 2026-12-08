"""Native-repeat controls for prior short trajectory failures; no tolerance relaxation."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import gs_validate as frozen
from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/remaining_20261009/gs_repeats'
GROUPS = ('native_a', 'native_b', 'project')


def prepare():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU preparation allocation required')
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT / 'criteria.json', {'wrapper_sha256': sha(Path(__file__)), 'suites': ['p1', 'p3'],
        'roles': list(GROUPS), 'iterations': 162, 'p3_compared_iterations': 160,
        'original_failed_thresholds_preserved': True,
        'exact_gates': ['Same camera sequences and learning rates', 'Same first loss within previously frozen2e-6',
                        'No project import in official references', 'Finite complete per-step loss traces'],
        'trajectory_numeric_policy': 'Report native/native versus project/native deltas and density counts. Do not invent equivalence from two repeats or require a quality gain.',
        'expected_GPU_minutes': [3, 8], 'GPU_hard_seconds': 600})
    for group in GROUPS:
        frozen.BASE = OUT / group
        frozen.prepare()


def worker(group, suite):
    if read(OUT / 'criteria.json')['wrapper_sha256'] != sha(Path(__file__)):
        raise ValueError('Frozen wrapper changed')
    frozen.BASE = OUT / group
    frozen.worker(SimpleNamespace(suite=suite, arm='continuous' if group == 'project' else 'native', resume=False))


def compare():
    reports = []
    for suite in ('p1', 'p3'):
        traces = {group: read(OUT / group / f'{suite}_{"continuous" if group == "project" else "native"}/observer/trace.json') for group in GROUPS}
        count = 162 if suite == 'p1' else 160
        selected = {group: [r for r in value['rows'] if r['iteration'] <= count] for group, value in traces.items()}
        checks = {'complete_finite_losses': all(len(rows) == count and all(math.isfinite(r['loss']) for r in rows) for rows in selected.values()),
                  'native_references_no_project_import': all(not traces[g]['reference_p4_imports'] for g in ('native_a', 'native_b'))}
        differences = {}
        for group in ('native_b', 'project'):
            a, b = selected['native_a'], selected[group]
            checks[group + '_camera_sequence'] = [r['camera'] for r in a] == [r['camera'] for r in b]
            checks[group + '_LR_sequence'] = [r['lr'] for r in a] == [r['lr'] for r in b]
            checks[group + '_first_loss'] = abs(a[0]['loss'] - b[0]['loss']) <= 2e-6
            deltas = [abs(x['loss'] - y['loss']) for x, y in zip(a, b)]
            ea, eb = traces['native_a']['events'], traces[group]['events']
            differences[group] = {'max_loss_abs_delta': max(deltas), 'mean_loss_abs_delta': sum(deltas) / len(deltas),
                                  'last_loss_abs_delta': deltas[-1],
                                  'density_and_reset_trigger_sequence_equal': [(x['iteration'], x['method'], x['caller']) for x in ea] == [(x['iteration'], x['method'], x['caller']) for x in eb],
                                  'density_count_sequence_equal': [(x['before'], x['after']) for x in ea] == [(x['before'], x['after']) for x in eb]}
        reports.append({'suite': suite, 'status': 'PASS_INPUT_LR_LOSS_ACCOUNTING' if all(checks.values()) else 'FAIL',
                        'checks': checks, 'differences_vs_native_a': differences,
                        'strict_long_trajectory_equivalence': 'UNVERIFIED; original strict FAIL preserved',
                        'trace_sha256': {g: sha(OUT / g / f'{suite}_{"continuous" if g == "project" else "native"}/observer/trace.json') for g in GROUPS}})
    save(OUT / 'comparison.json', {'status': 'COMPLETE_REPEAT_CONTROLS', 'suites': reports,
                                   'formal_models_or_protocol_modified': False})


def run():
    started = time.monotonic()
    for suite in ('p1', 'p3'):
        for group in GROUPS:
            with (OUT / f'{suite}_{group}.log').open('x') as stream:
                subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), 'worker', '--group', group, '--suite', suite],
                               cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True,
                               timeout=max(1, 570 - (time.monotonic() - started)))
    compare()
    save(OUT / 'execution.json', {'job_id': os.environ['SLURM_JOB_ID'], 'wall_seconds': time.monotonic() - started})
    print('GS native-repeat controls complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'gpu', 'worker', 'compare'])
    parser.add_argument('--suite', choices=['p1', 'p3'])
    parser.add_argument('--group', choices=GROUPS)
    args = parser.parse_args()
    {'prepare': prepare, 'gpu': run, 'worker': lambda: worker(args.group, args.suite), 'compare': compare}[args.mode]()
