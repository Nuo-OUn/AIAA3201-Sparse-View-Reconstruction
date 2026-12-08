"""Independent CPU acceptance of the approved 36-action selective rerun.

No imports from p4, no training, no generation, no scheduler operations.
All outputs go to a fresh validation directory; original evidence is read-only.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/selective_rerun'
CRITERIA = BASE / 'postrun_criteria_v3.json'
PLAN_SHA = '700e254f67882bf57d245d9404a92a18325ac956133b1acc3ec975d08de7d87d'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def prepare():
    assert sha(BASE / 'plan.json') == PLAN_SHA
    write(CRITERIA, {'scope': 'Post-run lineage, completion, CPU recovery-state inspection and independent metric aggregation; not official benchmark reproduction or a new renderer comparison.',
                    'plan_sha256': PLAN_SHA, 'script_sha256': sha(Path(__file__)),
                    'completion': 'All 36 actions and three runner_complete receipts; missing actions UNVERIFIED, contradictory completed receipts FAIL.',
                    'lineage': 'Exact checkpoint, generation/render parent hashes; all R1 generated RGB paired; R2 branch-specific by protocol.',
                    'training': 'Exactly 3000 optimizer updates per stage and all saved Adam group step counters advance by 3000 from the declared parent; all parameter/Adam tensors finite.',
                    'sampling': 'Exact Python RNG/remaining real queue compared to historical C0 at 10000/13000; exact independent private pseudo RNG/queue replay per round.',
                    'learning_rate': 'Independent locked-config double-precision schedule calculation; relative tolerance 1e-12, absolute tolerance 1e-15 for logarithm/exponential rounding only.',
                    'metrics': 'Exact held-out filename/hash coverage, saved-render hashes, per-frame PSNR reconstructed from MSE and arithmetic means. Absolute tolerance 1e-12 for double-precision aggregation only. Old/new deltas descriptive; no quality threshold, winner selection or retuning.',
                    'limits': ['Endpoint Adam state and lineage cannot prove each intermediate CUDA gradient; separate local update/restore tests supply that evidence.',
                               'Identical real-view selection does not imply identical Torch random consumption after topology changes.',
                               'No assumption that C2 improves C1. Existing test scenes were already inspected.'],
                    'created_at': datetime.now(timezone.utc).isoformat()})
    print(json.dumps({'status': 'CRITERIA_FROZEN', 'path': str(CRITERIA), 'sha256': sha(CRITERIA)}))


def canonical_output_path(output):
    resolved = (ROOT / output).resolve()
    resolved_base = BASE.resolve()
    assert resolved.is_relative_to(resolved_base) and resolved != resolved_base
    # runs/ is symlinked to SSD; validate the physical target, then retain the
    # project-relative lexical namespace used by all provenance receipts.
    return BASE / resolved.relative_to(resolved_base)


def check(output):
    import torch
    import numpy as np
    torch.set_num_threads(2)
    output = canonical_output_path(output)
    assert not output.exists(), 'Output must be new'
    criteria = load(CRITERIA)
    assert criteria['script_sha256'] == sha(Path(__file__))
    assert sha(BASE / 'plan.json') == PLAN_SHA == criteria['plan_sha256']
    plan = load(BASE / 'plan.json')
    files = {}

    def record(path):
        path = Path(path)
        name = path.relative_to(ROOT).as_posix()
        files[name] = {'sha256': sha(path), 'bytes': path.stat().st_size}
        return files[name]['sha256']

    base_report = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
                   'plan_sha256': PLAN_SHA, 'criteria_sha256': record(CRITERIA),
                   'command': ['bash', 'scripts/run_python.sh', '-B', str(Path(__file__).relative_to(ROOT)), '--mode', 'check', '--output', str(output.relative_to(ROOT))],
                   'script_sha256': sha(Path(__file__)), 'GPU_used': False, 'old_results_modified': False}
    missing = []
    actions = []
    for scene in plan['scenes']:
        folder = ROOT / scene['output']
        runner = folder / 'runner_complete.json'
        if not runner.is_file():
            missing.append(str(runner.relative_to(ROOT)))
        for action in (a for a in plan['actions'] if a['scene'] == scene['scene']):
            complete = folder / '_execution' / action['id'].replace('/', '_') / 'complete.json'
            if not complete.is_file():
                missing.append(str(complete.relative_to(ROOT)))
    if missing:
        write(output / 'summary.json', {**base_report, 'status': 'UNVERIFIED_INCOMPLETE', 'missing_completion_receipts': missing,
                                        'checks_not_run': 'Final checkpoint/metrics validation waits for all 36 actions; no partial PASS inferred.', 'evidence_files': files})
        print(json.dumps({'status': 'UNVERIFIED_INCOMPLETE', 'missing_receipts': len(missing), 'output': str(output)}))
        return
    try:
        for name, row in plan['inputs'].items():
            assert record(ROOT / name) == row['sha256'], 'Frozen input changed: ' + name
        for name, expected in plan['required_integrated_source_sha256'].items():
            assert record(ROOT / name) == expected, 'Approved integrated source changed'
        companion = load(BASE / 'c0_reuse_receipt.json')
        record(BASE / 'c0_reuse_receipt.json')
        for name, row in companion['files'].items():
            expected = plan['required_integrated_source_sha256'].get(name, row['sha256'])
            assert record(ROOT / name) == expected, 'C0 reuse evidence changed: ' + name

        def optimizer_info(state):
            gaussian = state['gaussians']
            assert len(gaussian) == 12
            assert gaussian[1].shape[0] > 0
            for tensor in gaussian[1:10]:
                assert torch.isfinite(tensor).all().item(), 'Nonfinite Gaussian/recovery tensor'
            optimizer = gaussian[10]
            groups = {}
            for group in optimizer['param_groups']:
                assert len(group['params']) == 1
                saved = optimizer['state'][group['params'][0]]
                for value in saved.values():
                    if torch.is_tensor(value):
                        assert torch.isfinite(value).all().item(), 'Nonfinite Adam tensor'
                groups[group['name']] = {'step': float(saved['step']), 'lr': float(group['lr']),
                                         'eps': float(group['eps']), 'betas': list(group['betas'])}
            return {'groups': groups, 'points': int(gaussian[1].shape[0]),
                    'spatial_lr_scale': float(gaussian[11]), 'active_sh_degree': int(gaussian[0])}

        def checkpoint(path):
            record(path)
            state = torch.load(path, map_location='cpu', weights_only=False)
            small = {k: state[k] for k in ('iteration', 'config_hash', 'dataset_fingerprint', 'seed', 'protocol_hash',
                                          'camera_order', 'remaining_camera_indices', 'remaining_pseudo_indices', 'rng', 'timing')}
            small['sampling_protocol'] = state.get('sampling_protocol')
            small['pseudo_rng_state'] = state.get('pseudo_rng_state')
            small['optimizer_info'] = optimizer_info(state)
            del state
            return small

        def evaluate_summary(folder, iteration, test_frames):
            evaldir = folder / 'evaluation/test' / f'iteration_{iteration}'
            summary = load(evaldir / 'summary.json')
            perframe = load(evaldir / 'per_frame.json')
            record(evaldir / 'summary.json')
            assert record(evaldir / 'per_frame.json') == summary['per_frame_sha256']
            assert summary['status'] == 'complete' and summary['split'] == 'test'
            assert summary['iteration'] == iteration and not summary['diagnostic']
            assert summary['model_updated'] is False and summary['per_frame_alignment'] is False
            assert len(perframe) == len(test_frames)
            assert {r['image_name'] for r in perframe} == set(test_frames)
            assert len({r['image_name'] for r in perframe}) == len(perframe)
            for row in perframe:
                assert row['target_sha256'] == test_frames[row['image_name']]['processed_sha256']
                assert record(evaldir / row['render_path']) == row['render_sha256']
                for metric in ('mse', 'psnr_db', 'ssim', 'lpips_alex'):
                    assert math.isfinite(row[metric]), 'Nonfinite metric'
                assert row['mse'] > 0 and abs(-10 * math.log10(row['mse']) - row['psnr_db']) <= 1e-12
            metrics = {name: math.fsum(r[name] for r in perframe) / len(perframe) for name in ('psnr_db', 'ssim', 'lpips_alex')}
            assert summary['metrics']['frames'] == len(perframe)
            assert summary['metrics']['aggregation'] == 'arithmetic_mean_per_image'
            for name, value in metrics.items():
                assert abs(summary['metrics'][name] - value) <= 1e-12
            return {'metrics': metrics, 'frames': len(perframe), 'metric_protocol': summary['metric_protocol'],
                    'data_protocol_hash': summary['data_protocol_hash'], 'per_frame': perframe,
                    'summary_path': str((evaldir / 'summary.json').relative_to(ROOT))}

        scenes = []
        comparisons = []
        for scene in plan['scenes']:
            name = scene['scene']
            folder = ROOT / scene['output']
            runner = load(folder / 'runner_complete.json')
            record(folder / 'runner_complete.json')
            assert runner['status'] == 'complete' and runner['actions'] == scene['actions']
            assert runner['old_results_modified'] is False
            for action in (a for a in plan['actions'] if a['scene'] == name):
                complete_path = folder / '_execution' / action['id'].replace('/', '_') / 'complete.json'
                complete = load(complete_path)
                record(complete_path)
                assert complete['state'] == 'COMPLETE' and complete['exit_code'] == 0 and complete['action'] == action['id']
                assert {o['path'] for o in complete['outputs']} == {o['path'] for o in action['outputs']}
                for target in complete['outputs']:
                    assert record(ROOT / target['path']) == target['sha256']
                actions.append({'id': action['id'], 'status': 'PASS', 'seconds': complete['seconds']})
            old = ROOT / 'runs/part3' / name / 'seed2026'
            r0 = checkpoint(old / 'R0/checkpoints/latest.pth')
            c0 = {r: checkpoint(old / f'C0/R{r}/checkpoints/latest.pth') for r in (1, 2)}
            prepared = load(ROOT / 'data/prepared' / name / 'manifest.json')
            test_frames = {f['image_name']: f for f in prepared['frames'] if f['split'] == 'test'}
            train_names = {f['image_name'] for f in prepared['frames'] if f['split'] == 'train'}
            dataset = load(folder / '_dataset/manifest.json')
            assert set(dataset['input_names']).issubset(train_names)
            assert {f['name'] for f in dataset['frames']}.issubset(train_names)
            stage_rows = []
            paired = {}
            for branch in ('C1', 'C2'):
                parent = r0
                parent_path = old / 'R0/checkpoints/latest.pth'
                for round_number in (1, 2):
                    iteration = 7000 + 3000 * round_number
                    stage = folder / branch / f'R{round_number}'
                    status = load(stage / 'training_status.json')
                    protocol = load(stage / 'training_protocol.json')
                    record(stage / 'training_status.json')
                    record(stage / 'training_protocol.json')
                    state = checkpoint(stage / 'checkpoints/latest.pth')
                    assert status['status'] == 'complete' and status['iteration'] == iteration
                    assert status['optimizer_updates'] == 3000 and status['stage_initial_iteration'] == iteration - 3000
                    assert status['checkpoint_sha256'] == sha(stage / 'checkpoints/latest.pth')
                    assert protocol['parent_checkpoint_sha256'] == sha(parent_path)
                    assert protocol['branch'] == branch and protocol['round'] == round_number
                    assert state['iteration'] == iteration and state['config_hash'] == r0['config_hash']
                    assert state['dataset_fingerprint'] == r0['dataset_fingerprint'] and state['seed'] == 2026
                    assert state['protocol_hash'] == status['protocol_hash'] == protocol['protocol_hash']
                    assert digest({k: v for k, v in protocol.items() if k != 'protocol_hash'}) == protocol['protocol_hash']
                    assert state['sampling_protocol'] == protocol['sampling_protocol'] == 'independent_pseudo_rng_v1'
                    assert protocol['legacy_parent_adoption_authorized'] is (round_number == 1)
                    assert protocol['optimizer'] == load(old / 'R0/training_protocol.json')['optimizer']
                    assert state['camera_order'] == c0[round_number]['camera_order']
                    assert state['rng']['python'] == c0[round_number]['rng']['python']
                    assert state['remaining_camera_indices'] == c0[round_number]['remaining_camera_indices']
                    info, parent_info = state['optimizer_info'], parent['optimizer_info']
                    assert info['spatial_lr_scale'] == parent_info['spatial_lr_scale']
                    assert info['groups'].keys() == parent_info['groups'].keys()
                    opt = protocol['optimizer']
                    iteration_range = range(iteration - 2999, iteration + 1)
                    density_steps = {step for step in iteration_range if step < opt['densify_until_iter'] and step > opt['densify_from_iter'] and step % opt['densification_interval'] == 0}
                    opacity_reset_steps = {step for step in iteration_range if step < opt['densify_until_iter'] and step % opt['opacity_reset_interval'] == 0}
                    effective_updates = {}
                    for group, values in info['groups'].items():
                        before = parent_info['groups'][group]
                        rebound = density_steps | (opacity_reset_steps if group == 'opacity' else set())
                        expected_increment = 3000 - len(rebound)
                        assert values['step'] == before['step'] + expected_increment, (name, branch, round_number, group, values, before, sorted(rebound))
                        effective_updates[group] = expected_increment
                        assert values['eps'] == before['eps'] and values['betas'] == before['betas']
                    opt = protocol['optimizer']
                    fraction = min(1., max(0., iteration / opt['position_lr_max_steps']))
                    scale = info['spatial_lr_scale']
                    rates = {'xyz': math.exp(math.log(opt['position_lr_init'] * scale) * (1 - fraction) + math.log(opt['position_lr_final'] * scale) * fraction),
                             'f_dc': opt['feature_lr'], 'f_rest': opt['feature_lr'] / 20,
                             'opacity': opt['opacity_lr'], 'scaling': opt['scaling_lr'], 'rotation': opt['rotation_lr']}
                    assert info['groups'].keys() == rates.keys()
                    for group, rate in rates.items():
                        assert math.isclose(info['groups'][group]['lr'], rate, rel_tol=1e-12, abs_tol=1e-15)
                    generated_folder = (ROOT / 'runs/baseline_foundation_20261007/fusion/shared_r1_v1' / name / branch / 'generation') if round_number == 1 else stage / 'generation'
                    generated = load(generated_folder / 'generated.json')
                    assert record(generated_folder / 'generated.json') == protocol['generated_manifest_sha256']
                    assert generated['inputs']['parent_checkpoint_sha256'] == sha(parent_path)
                    assert generated['inputs']['branch'] == branch and generated['inputs']['round'] == round_number
                    for rel, expected in generated['files'].items():
                        assert record(generated_folder / rel) == expected
                    accepted_weight_stats = []
                    for view in generated['views']:
                        assert set(view['reference_names']).issubset(set(dataset['input_names']))
                        assert view['parent_checkpoint_sha256'] == sha(parent_path)
                        weights = np.load(generated_folder / view['weights'], allow_pickle=False)
                        assert weights.shape == (view['height'], view['width'])
                        assert np.isfinite(weights).all() and ((weights >= 0) & (weights <= 1)).all()
                        accepted_weight_stats.append({'id': view['id'], 'accepted': view['accepted'],
                                                      'mean': float(np.mean(weights)), 'sum': float(np.sum(weights, dtype=np.float64)),
                                                      'positive_fraction': float(np.mean(weights > 0)),
                                                      'min': float(np.min(weights)), 'max': float(np.max(weights))})
                    if round_number == 1:
                        paired[branch] = {v['id']: {'rgb_sha256': generated['files'][v['rgb']], 'K': v['K'], 'w2c': v['w2c']} for v in generated['views']}
                    else:
                        rendered = load(stage / 'rendering/rendered.json')
                        assert record(stage / 'rendering/rendered.json') == generated['inputs']['rendered_manifest_sha256']
                        assert rendered['inputs']['parent_checkpoint_sha256'] == sha(parent_path)
                        assert rendered['inputs']['parent_iteration'] == iteration - 3000
                        assert rendered['inputs']['branch'] == branch and rendered['inputs']['round'] == round_number
                        assert rendered['inputs']['reference_poses_used'] is False
                        for rel, expected in rendered['files'].items():
                            assert record(stage / 'rendering' / rel) == expected
                        for view in rendered['views']:
                            assert set(view['references']).issubset(set(dataset['input_names']))
                    count = status['accepted_pseudo_views']
                    assert count == generated['accepted_count']
                    pseudo_rng = random.Random(2026 + 1000003 + round_number)
                    pseudo_queue = []
                    updates = 0
                    for step in range(iteration - 2999, iteration + 1):
                        if count and step % 4 == 0:
                            if not pseudo_queue:
                                pseudo_queue.extend(range(count))
                            pseudo_queue.pop(pseudo_rng.randint(0, len(pseudo_queue) - 1))
                            updates += 1
                    assert state['pseudo_rng_state'] == pseudo_rng.getstate()
                    assert state['remaining_pseudo_indices'] == pseudo_queue
                    assert state['timing']['pseudo_updates'] == updates
                    new_eval = evaluate_summary(stage, iteration, test_frames)
                    old_eval = evaluate_summary(old / branch / f'R{round_number}', iteration, test_frames)
                    c0_eval = evaluate_summary(old / 'C0' / f'R{round_number}', iteration, test_frames)
                    assert new_eval['metric_protocol'] == old_eval['metric_protocol'] == c0_eval['metric_protocol']
                    assert new_eval['data_protocol_hash'] == old_eval['data_protocol_hash'] == c0_eval['data_protocol_hash']
                    comparisons.append({'scene': name, 'branch': branch, 'round': round_number, 'frames': new_eval['frames'],
                                        'metrics_before_repair': old_eval['metrics'], 'metrics_after_repair': new_eval['metrics'],
                                        'retained_C0_metrics': c0_eval['metrics'],
                                        'after_minus_before': {k: new_eval['metrics'][k] - old_eval['metrics'][k] for k in new_eval['metrics']},
                                        'after_minus_C0': {k: new_eval['metrics'][k] - c0_eval['metrics'][k] for k in new_eval['metrics']},
                                        'interpretation': 'Descriptive values on previously observed test frames. No winner/strategy selection or acceptance threshold.',
                                        'evidence': {'old': old_eval['summary_path'], 'new': new_eval['summary_path'], 'C0': c0_eval['summary_path']}})
                    stage_rows.append({'branch': branch, 'round': round_number, 'iteration': iteration, 'optimizer_updates': 3000,
                                       'parent_path': str(parent_path.relative_to(ROOT)), 'parent_sha256': sha(parent_path),
                                       'checkpoint_sha256': sha(stage / 'checkpoints/latest.pth'),
                                       'real_rng_queue_equals_C0': True, 'pseudo_rng_queue_replay': True,
                                       'pseudo_loss_evaluations': updates, 'accepted_generated_views': count, 'optimizer_info': info,
                                       'optimizer_step_calls': 3000, 'real_view_selections': 3000,
                                       'per_parameter_effective_Adam_increments': effective_updates,
                                       'density_rebinding_steps': sorted(density_steps), 'opacity_reset_steps': sorted(opacity_reset_steps),
                                       'pseudo_evaluations_on_density_steps': sum(step % 4 == 0 for step in density_steps) if count else 0,
                                       'pseudo_evaluations_with_direct_parameter_update': updates - (sum(step % 4 == 0 for step in density_steps) if count else 0),
                                       'density_step_caveat': 'Skipped Adam increments do not imply zero effect of a loss/backward/density-control iteration; do not classify these iterations as absent supervision.',
                                       'accepted_weight_statistics': accepted_weight_stats,
                                       'training_seconds': status['training_seconds']})
                    parent, parent_path = state, stage / 'checkpoints/latest.pth'
            assert paired['C1'] == paired['C2'], 'R1 generated observations are not paired'
            scenes.append({'scene': name, 'stages': stage_rows, 'shared_R1_RGB_exact': True,
                           'all_real_view_end_states_match_retained_C0': True,
                           'runner_seconds': runner['seconds']})
        assert len(actions) == 36 and len(comparisons) == 12
        elapsed_by_action = {kind: math.fsum(row['seconds'] for row in actions if row['id'].endswith('/' + kind)) for kind in ('fit', 'eval', 'render', 'gen')}
        report = {**base_report, 'status': 'PASS_SCOPED_SELECTIVE_REPAIR_ACCEPTANCE', 'actions': actions, 'scenes': scenes,
                  'measured_elapsed_seconds_by_action_kind': elapsed_by_action,
                  'counter_semantics_diagnosis': {'path': 'native_adam_counter_diagnosis/summary.json', 'sha256': sha(BASE / 'native_adam_counter_diagnosis/summary.json')},
                  'descriptive_comparisons': comparisons, 'evidence_files': files, 'criteria_limits': criteria['limits'],
                  'does_not_establish': ['Full official training reproduction', 'GeoQuery reference-depth equivalence', 'C2 superiority', 'Unseen-test generalization']}
        write(output / 'summary.json', report)
        write(output / 'descriptive_metrics.json', {'rows': comparisons, 'selection_performed': False})
        print(json.dumps({'status': report['status'], 'actions': len(actions), 'training_stages': len(comparisons), 'evidence_files': len(files), 'output': str(output)}))
    except Exception as error:
        write(output / 'summary.json', {**base_report, 'status': 'FAIL_POSTRUN_CHECK', 'error_type': type(error).__name__,
                                        'error': str(error), 'passed_action_receipts': actions, 'evidence_files': files,
                                        'note': 'A validation assertion failed; this does not alone identify whether the experiment or checker is wrong. Preserve outputs and diagnose before changing protocol.'})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'check'), required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    else:
        if args.output is None:
            parser.error('--output must select a fresh evidence directory')
        check(args.output)
