"""Independent CPU review and immutable C0 reuse receipt; no experiment writes.

Only creates the two new review JSON files. Existing plans, source, checkpoints,
datasets and results are read-only. Run on HPC with the existing Part 1 Python.
"""
from __future__ import annotations
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/selective_rerun'
PLAN = OUT / 'plan.json'
SCRIPT = 'scripts/baseline_foundation_20261007/selective_rerun.py'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def flag(argv, key):
    return argv[argv.index(key) + 1] if key in argv else None


def main():
    import torch
    plan = load(PLAN)
    plan_sha = sha(PLAN)
    checked = {}

    def bind(path):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        rel = path.relative_to(ROOT).as_posix()
        row = {'sha256': sha(path), 'bytes': path.stat().st_size}
        checked[rel] = row
        return row['sha256']

    for name, expected in plan['inputs'].items():
        assert bind(name) == expected['sha256'], name
    original_inputs_sha = signature(plan['inputs'])
    mapping_path = ROOT / 'runs/baseline_foundation_20261007/fusion/integration_mapping.json'
    mapping = load(mapping_path)
    assert bind('p4/part3/trainer.py') == mapping['original_product_sha256']
    assert bind('p4/part3/__main__.py') == mapping['cli_original_sha256']
    candidate = ROOT / 'scripts/baseline_foundation_20261007/fusion_candidate_trainer.py'
    assert bind(candidate) == mapping['tested_isolated_candidate_sha256']
    tree = ast.parse(candidate.read_text(encoding='utf-8'))
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_pseudo_index')
    namespace = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(candidate), 'exec'), namespace)
    pseudo_index = namespace['_pseudo_index']
    scenes = []
    cfg_hash = signature(load(ROOT / 'configs/part3.json'))
    for scene in plan['scenes']:
        name = scene['scene']
        old = ROOT / 'runs/part3' / name / 'seed2026'
        dataset = ROOT / scene['dataset_clone']['source']
        dm = load(dataset / 'manifest.json')
        prepared = ROOT / 'data/prepared' / name
        pm = load(prepared / 'manifest.json')
        split = {f['image_name']: f['split'] for f in pm['frames']}
        actual_names = {f['name'] for f in dm['frames']}
        permitted = set(dm['input_names'])
        assert all(split.get(n) == 'train' for n in actual_names | permitted)
        for extra in (prepared / 'manifest.json', prepared / 'eval_reference.json', dataset / 'manifest.json'):
            bind(extra)
        for extra in (dataset / 'sparse/0').glob('*'):
            if extra.is_file():
                bind(extra)
        stages = []
        previous_sha = None
        initial = None
        checkpoints = {}
        for stage, iteration in [('R0', 7000), ('C0/R1', 10000), ('C0/R2', 13000)]:
            folder = old / stage
            checkpoint = folder / 'checkpoints/latest.pth'
            checkpoint_sha = bind(checkpoint)
            status = load(folder / 'training_status.json')
            protocol = load(folder / 'training_protocol.json')
            assert status['status'] == 'complete' and status['iteration'] == iteration
            assert status['checkpoint_sha256'] == checkpoint_sha
            assert protocol['parent_checkpoint_sha256'] == previous_sha
            assert protocol['config_hash'] == cfg_hash
            assert protocol['generated_manifest_sha256'] is None
            assert protocol['dataset_manifest_sha256'] == sha(dataset / 'manifest.json')
            assert protocol['source_manifest_sha256'] == sha(prepared / 'manifest.json')
            if initial is None:
                initial = protocol
            assert protocol['dataset_fingerprint'] == initial['dataset_fingerprint']
            assert protocol['optimizer'] == initial['optimizer']
            assert protocol['seed'] == initial['seed'] == 2026
            for extra in folder.rglob('*.json'):
                bind(extra)
            bind(folder / 'point_cloud' / f'iteration_{iteration}' / 'point_cloud.ply')
            evaluation = load(folder / 'evaluation/test' / f'iteration_{iteration}' / 'summary.json')
            assert evaluation['status'] == 'complete'
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            checkpoints[stage] = {'rng': state['rng']['python'], 'queue': state['remaining_camera_indices'],
                                  'order': state['camera_order'], 'iteration': state['iteration']}
            del state
            stages.append({'stage': stage, 'checkpoint': str(checkpoint.relative_to(ROOT)),
                           'checkpoint_sha256': checkpoint_sha, 'parent_sha256': previous_sha,
                           'iteration': iteration, 'dataset_fingerprint': protocol['dataset_fingerprint'],
                           'protocol_hash': protocol['protocol_hash'], 'evaluation_summary': str((folder / 'evaluation/test' / f'iteration_{iteration}' / 'summary.json').relative_to(ROOT))})
            previous_sha = checkpoint_sha
        r0_sha = stages[0]['checkpoint_sha256']
        pairs = []
        manifests = []
        for branch in ('C1', 'C2'):
            folder = ROOT / 'runs/baseline_foundation_20261007/fusion/shared_r1_v1' / name / branch / 'generation'
            generation = load(folder / 'generated.json')
            assert generation['inputs']['parent_checkpoint_sha256'] == r0_sha
            assert generation['inputs']['config_hash'] == cfg_hash
            for view in generation['views']:
                assert set(view['reference_names']).issubset(permitted)
                assert all(split[n] == 'train' for n in view['reference_names'])
                assert view['parent_checkpoint_sha256'] == r0_sha
                assert bind(folder / view['rgb']) == generation['files'][view['rgb']]
            manifests.append(generation)
        first, second = manifests
        assert len(first['views']) == len(second['views'])
        for a, b in zip(first['views'], second['views']):
            assert a['id'] == b['id'] and a['K'] == b['K'] and a['w2c'] == b['w2c']
            assert first['files'][a['rgb']] == second['files'][b['rgb']]
            pairs.append({'id': a['id'], 'same_rgb_sha256': first['files'][a['rgb']]})
        real_sequence = []
        stream = random.Random()
        stream.setstate(checkpoints['R0']['rng'])
        queue = list(checkpoints['R0']['queue'])
        order = checkpoints['R0']['order']
        boundary_checks = []
        for step in range(7001, 13001):
            if not queue:
                queue.extend(range(len(order)))
            real_sequence.append(order[queue.pop(stream.randint(0, len(queue) - 1))])
            if step in (10000, 13000):
                saved = checkpoints['C0/R1' if step == 10000 else 'C0/R2']
                assert order == saved['order']
                assert stream.getstate() == saved['rng'] and queue == saved['queue']
                boundary_checks.append({'iteration': step, 'real_rng_and_queue_match_historical_C0': True})
        isolated_checks = []
        for pseudo_count in (0, 1, 8, 32):
            real = random.Random()
            real.setstate(checkpoints['R0']['rng'])
            q = list(checkpoints['R0']['queue'])
            observed = []
            for round_number in (1, 2):
                prng = random.Random(2026 + 1000003 + round_number)
                pq = []
                for step in range(7001 + 3000 * (round_number - 1), 7001 + 3000 * round_number):
                    if not q:
                        q.extend(range(len(order)))
                    observed.append(order[q.pop(real.randint(0, len(q) - 1))])
                    if pseudo_count and step % 4 == 0:
                        pseudo_index(pq, pseudo_count, prng)
            assert observed == real_sequence
            isolated_checks.append({'pseudo_count': pseudo_count, 'all_6000_real_selections_equal_historical_C0': True})
        actions = [a for a in plan['actions'] if a['scene'] == name]
        assert len(actions) == 12
        for action in actions:
            argv = action['argv']
            branch = action['branch']
            round_number = action['round']
            new = scene['output']
            if action['kind'] == 'fit':
                expected = scene['old_R0'] if round_number == 1 else f'{new}/{branch}/R1/checkpoints/latest.pth'
                assert flag(argv, '--parent') == expected
                assert flag(argv, '--dataset') == scene['dataset_clone']['target']
                assert flag(argv, '--generated') == (f'runs/baseline_foundation_20261007/fusion/shared_r1_v1/{name}/{branch}/generation' if round_number == 1 else f'{new}/{branch}/R2/generation')
                assert ('--allow-legacy-parent' in argv) == (round_number == 1)
            elif action['kind'] == 'render':
                assert flag(argv, '--parent') == f'{new}/{branch}/R1/checkpoints/latest.pth'
                assert flag(argv, '--dataset') == scene['dataset_clone']['target']
            elif action['kind'] == 'gen':
                assert flag(argv, '--rendered') == f'{new}/{branch}/R2/rendering'
            else:
                assert action['kind'] == 'eval' and flag(argv, '--split') == 'test'
            for item in action['outputs']:
                assert item['path'].startswith(new + '/')
            assert action['kind'] == 'eval' or '--prepared' not in argv
        scenes.append({'scene': name, 'stages': stages, 'shared_R1_pairs': pairs,
                       'registered_train_names': sorted(actual_names), 'permitted_input_names': sorted(permitted),
                       'heldout_used_in_training_or_generation_inputs': False,
                       'C0_sampling_boundaries': boundary_checks, 'candidate_sampling_checks': isolated_checks,
                       'real_6000_sequence_sha256': signature(real_sequence), 'R2_lineage_check': 'PASS',
                       'result_write_paths_confined_to_candidate': True})
    guards = []
    for label, args in [('missing_approval', []), ('not_approved_template', ['--approval', str(OUT / 'approval_template.NOT_APPROVED.json')])]:
        argv = [sys.executable, '-B', SCRIPT, '--mode', 'run', '--scene', 'Waymo-405841'] + args
        run = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True)
        assert run.returncode != 0 and 'PermissionError' in run.stderr
        assert all(not (ROOT / s['output']).exists() for s in plan['scenes'])
        guards.append({'case': label, 'argv': argv, 'exit_code': run.returncode, 'stdout': run.stdout,
                       'stderr': run.stderr, 'no_candidate_output_created': True})
    assert sha(PLAN) == plan_sha and signature(load(PLAN)['inputs']) == original_inputs_sha
    for name, row in checked.items():
        assert sha(ROOT / name) == row['sha256'], 'Read-time mutation: ' + name
    metadata = {'created_at': datetime.now(timezone.utc).isoformat(), 'command': ['bash', 'scripts/run_python.sh', '-B', str(Path(__file__).relative_to(ROOT))],
                'script_sha256': sha(Path(__file__)), 'plan_sha256': plan_sha}
    receipt = {**metadata, 'status': 'PASS_SCOPED_REUSE_PROVENANCE', 'scenes': scenes, 'files': checked,
               'limitation': 'Independent companion receipt. Original 334-file execution plan deliberately unchanged. Recheck this receipt before final baseline freeze; runner does not itself enforce this companion C0 receipt.'}
    save(OUT / 'c0_reuse_receipt.json', receipt)
    review = {**metadata, 'status': 'PASS_SCOPED_PLAN_AND_CPU_GUARDS', 'frozen_plan_inputs_verified': 334,
              'C0_reuse_receipt': {'path': 'c0_reuse_receipt.json', 'sha256': sha(OUT / 'c0_reuse_receipt.json')},
              'checks': {'36_action_lineage': 'PASS', 'shared_R0': 'PASS', 'shared_R1_RGB': 'PASS',
                         'all_6000_real_sampling_C0_C1_C2': 'PASS_CPU', 'training_generation_train_only': 'PASS',
                         'preserve_old_results': 'PASS_STATIC_AND_GUARD', 'deny_unapproved_run': 'PASS'},
              'guard_tests': guards, 'blocked_before_authorization': True, 'integrated': False, 'jobs_submitted': 0,
              'blocking_code_findings': [], 'scope_limits': ['No approved run was executed.', 'R2 generated pixels may differ by branch; this is an explicitly recorded closed-loop protocol.',
              'CPU sampling replay does not establish identical CUDA numerical trajectories, which are not expected after pseudo supervision changes parameters.',
              'This plan review does not validate GeoQuery depth quality or official benchmark convergence.'],
              'source_hashes': {p: checked[p]['sha256'] for p in checked if p.startswith(('p4/', 'scripts/'))}}
    save(OUT / 'read-only_review.json', review)
    print(json.dumps({'status': review['status'], 'scenes': len(scenes), 'bound_files': len(checked), 'guard_cases': len(guards)}))


if __name__ == '__main__':
    main()
