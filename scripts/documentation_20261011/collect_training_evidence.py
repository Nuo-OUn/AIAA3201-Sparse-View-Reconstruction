"""Collect existing frozen baseline evidence, without training or GPU imports.

Run from the HPC project root with envs/part1/bin/python.  This script reads
saved losses and evaluates no images: approved validation membership is applied
by the project's existing publication CLI.  It refuses to overwrite its output.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, default=Path('runs/project_documentation_20261011'))
    args = parser.parse_args()
    root = args.root.absolute()
    output = args.output if args.output.is_absolute() else root / args.output
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'training_evidence.json'
    if target.exists() or (output / 'training_sources').exists():
        raise FileExistsError('Choose a fresh output; preserve previously collected evidence')
    artifacts = {}

    def read(relative, copy=True):
        path = root / relative
        raw = path.read_bytes()
        if copy and relative not in artifacts:
            mirror = output / 'training_sources' / relative
            mirror.parent.mkdir(parents=True, exist_ok=True)
            mirror.write_bytes(raw)
            artifacts[relative] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                                   'local_copy': str(mirror.relative_to(output)).replace('\\', '/')}
        return json.loads(raw)

    def optional(relative):
        return read(relative) if (root / relative).is_file() else None

    registry_path = 'runs/baseline_practical_closure_20261011/release_v1/result_registry.json'
    registry = read(registry_path)
    cases, validation_commands = [], []
    for source in registry['cases']:
        rel = source['source_case']
        model = rel.split('/evaluation/')[0]
        part = 'part2' if rel.startswith('runs/part2/') else ('part1' if rel.startswith('runs/part1/') else 'part3')
        test_source = read(rel + '/summary.json')
        test_formal = read(source['verified_summary_path'])
        assert test_formal['metrics'] == source['metrics']
        entry = {
            'source_case': rel, 'model_directory': model, 'part': part,
            'scene': source['scene'], 'display_name': source['display_name'],
            'comparison_group': source['comparison_group'], 'iteration': source.get('iteration'),
            'final_model': part != 'part3' or source.get('iteration') == 13000,
            'test': {'status': 'AVAILABLE', 'metrics': source['metrics'],
                     'source_summary': source['verified_summary_path'],
                     'model_inputs': test_source.get('inputs'), 'coverage': source['coverage']},
            'train': {'status': 'MISSING', 'reason': 'No saved full-training-set metric evaluation found for this selected model; sampled optimization loss is not a train-set PSNR/SSIM/LPIPS.'},
            'validation': {'status': 'MISSING', 'reason': 'No saved formal validation evaluation found for this selected model.'},
            'validation_curve': [], 'evidence_paths': [],
        }
        entry['saved_evaluation_summaries'] = sorted(str(p.relative_to(root)).replace('\\', '/') for p in (root / model / 'evaluation').rglob('summary.json'))
        assert not any('/train/' in p or '/training/' in p for p in entry['saved_evaluation_summaries'])
        if part == 'part2':
            command = read(model + '/native_command.json')
            complete = read(model + '/native_complete.json')
            status = read(model + '/part2_complete.json')
            manifest = read(model + '/input_manifest.json')
            metadata = read(model + '/model/metadata.json')
            log = root / model / 'native.log'
            dest = output / 'training_sources' / model / 'native.log'
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(log, dest)
            artifacts[model + '/native.log'] = {'sha256': sha(log), 'bytes': log.stat().st_size,
                'local_copy': str(dest.relative_to(output)).replace('\\', '/')}
            entry.update(seed=command['seed'], seed_role='native training seed; point-cloud export separately uses 2026',
                protocol_hash=complete['protocol_hash'], training_status=complete['status'],
                model_hashes_recorded=complete['model_sha256'], attempted_frames=status['attempted_frames'],
                exported_keyframes=status['registered_frames'], training_seconds=complete['elapsed_seconds'],
                final_loss={'status': 'MISSING', 'reason': 'Original native run did not save scalar training-loss history; diagnostic replay loss cannot be substituted.'},
                training_curve=[], model_selection={'rule': 'predefined_native_online_end_of_sequence',
                    'description': 'Use the original default online endpoint after processing the input sequence. This is not a converged offline model or a best-validation checkpoint.',
                    'evidence': [model + '/native_command.json', model + '/native_complete.json', model + '/part2_complete.json', 'configs/part2.json']})
            entry['actual_gaussian_updates'] = {'status': 'NOT_RECORDED_IN_ORIGINAL_RUN',
                'configured_iterations_per_optimization_loop': 30,
                'warning': 'Do not multiply input frame count or exported keyframe count by 30; bootstrap and empty-model calls differ.'}
            if source['scene'] == 'Re10k-1':
                setting = source.get('setting', model.rsplit('/', 1)[-1])
                diag = f'runs/baseline_foundation_20261007/followthrough_20261009/i3dgs/re10k_{setting}_strict/epoch_0/diagnostic_validation/summary.json'
                d = read(diag)
                entry['excluded_diagnostic_validation'] = {'summary_path': diag, 'metrics': d['metrics'],
                    'model_hashes': d['model_inputs']['model_sha256'],
                    'same_hierarchy_as_selected_baseline': d['model_inputs']['model_sha256']['hierarchy.ply'] == complete['model_sha256']['hierarchy.ply'],
                    'reason': 'Explicit diagnostic=True/formal_baseline=False and a different hierarchy hash; not the selected baseline model.'}
                assert entry['excluded_diagnostic_validation']['same_hierarchy_as_selected_baseline'] is False
                entry['actual_gaussian_updates']['diagnostic_replay_updates'] = 30
                entry['actual_gaussian_updates']['diagnostic_evidence'] = 'runs/baseline_foundation_20261007/i3dgs_trace_audit.json'
            entry['evidence_paths'] = [model + '/' + n for n in ['native_command.json', 'native_complete.json', 'part2_complete.json', 'input_manifest.json', 'native.log']]
        else:
            protocol = read(model + '/training_protocol.json')
            status = read(model + '/training_status.json')
            trace = read(model + '/training_trace.json')
            optional(model + '/run_config.json')
            optional(model + '/inputs.json')
            entry.update(seed=protocol['seed'], seed_role='Gaussian optimization seed',
                protocol_hash=protocol['protocol_hash'], training_status=status['status'],
                training_seconds=status['training_seconds'], training_curve=trace,
                optimizer_updates_in_stage=status.get('optimizer_updates'),
                model_hashes_recorded={'evaluated_ply': test_source['inputs']['ply_sha256'],
                    'checkpoint': status.get('checkpoint_sha256')},
                model_selection={'rule': 'predefined_final_iteration',
                    'iteration': source.get('iteration'),
                    'description': 'The current frozen registry uses this configured final endpoint, rather than a best-validation checkpoint. This statement does not claim that the project history or protocol was never informed by inspected test results.',
                    'evidence': [model + '/training_status.json', model + '/training_protocol.json', 'configs/' + part + '.json']},
                evidence_paths=[model + '/' + n for n in ['training_status.json', 'training_protocol.json', 'training_trace.json']])
            last = trace[-1]
            assert last['iteration'] == source['iteration'] == status['iteration']
            if part == 'part1':
                entry['final_loss'] = {'status': 'AVAILABLE', 'kind': 'raw_single_sampled_real_view_before_update_not_EMA',
                    'iteration': last['iteration'], 'real_loss': last['training_loss'],
                    'l1': last['training_l1'], 'ssim': last['training_ssim'],
                    'formula': '(1 - 0.2) * L1 + 0.2 * (1 - SSIM)',
                    'not_full_train_set_metric': True, 'source': model + '/training_trace.json'}
                entry['snapshot_boundary'] = protocol['snapshot_boundary']
            else:
                entry['final_loss'] = {'status': 'AVAILABLE', 'kind': 'raw_single_sampled_real_view_and_optional_pseudo_view_before_update_not_EMA',
                    'iteration': last['iteration'], 'real_loss': last['real_loss'], 'pseudo_loss': last['pseudo_loss'],
                    'pseudo_coefficient': protocol['pseudo_lambda'],
                    'total_loss_reconstructed_from_logged_terms': last['real_loss'] + (protocol['pseudo_lambda'] * last['pseudo_loss'] if last['pseudo_loss'] is not None else 0),
                    'not_full_train_set_metric': True, 'source': model + '/training_trace.json'}
                entry['pseudo_every'] = protocol['pseudo_every']
                entry['accepted_pseudo_views'] = status['accepted_pseudo_views']
                entry['parent_checkpoint_sha256'] = protocol['parent_checkpoint_sha256']
                entry['generated_manifest_sha256'] = protocol['generated_manifest_sha256']
                entry['snapshot_boundary'] = protocol['snapshot_boundary']
            # Use the exact publication entry requested in AGENTS.md.  It hashes
            # saved RGBs, selects the frozen validation membership, and averages
            # existing per-image metrics.  It never renders or optimizes a model.
            for directory in sorted((root / model / 'evaluation' / 'validation').glob('iteration_*'), key=lambda p: int(p.name.split('_')[-1])):
                source_rel = str(directory.relative_to(root)).replace('\\', '/')
                raw = read(source_rel + '/summary.json')
                read(source_rel + '/per_frame.json')
                dest = output / 'validation_tables' / Path(model).relative_to('runs') / directory.name
                cmd = [sys.executable, '-B', '-m', 'p4.validation_results', '--source', str(directory), '--output', str(dest)]
                result = subprocess.run(cmd, cwd=root, text=True, capture_output=True)
                validation_commands.append({'argv': cmd, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
                if result.returncode:
                    raise RuntimeError(result.stderr)
                approved = json.loads((dest / 'summary.json').read_text())
                row = {'iteration': raw['iteration'], 'metrics': approved['metrics'],
                       'coverage': approved['coverage'], 'source': source_rel,
                       'approved_summary': str((dest / 'summary.json').relative_to(root)).replace('\\', '/'),
                       'approved_summary_sha256': sha(dest / 'summary.json'),
                       'model_ply_sha256': raw['inputs']['ply_sha256']}
                entry['validation_curve'].append(row)
                if raw['iteration'] == source['iteration']:
                    assert raw['inputs']['ply_sha256'] == test_source['inputs']['ply_sha256']
                    entry['validation'] = {'status': 'AVAILABLE', **row, 'same_model_as_test': True}
        cases.append(entry)

    config_paths = ['configs/part1.json', 'configs/part2.json', 'configs/part3.json', 'configs/part1_extensions.json',
                    'configs/evaluation_protocols/content_disjoint_v1.json', 'configs/evaluation_protocols/content_disjoint_validation_v1.json']
    for path in config_paths:
        read(path)
    read('runs/baseline_foundation_20261007/i3dgs_trace_audit.json')

    # Prepared seeds are not repeated experiments.  Search actual run protocols
    # across the full runs tree; skip image arrays and heavyweight checkpoints.
    seed_inventory = []
    skipped = {'point_cloud', 'checkpoints', 'renders', 'gt', 'input', 'dataset', 'images', 'generation', 'rendering', 'training_sources'}
    for directory, dirs, files in os.walk(root / 'runs', followlinks=False):
        dirs[:] = [d for d in dirs if d not in skipped]
        for name in ('training_protocol.json', 'native_command.json'):
            if name in files:
                path = Path(directory) / name
                data = json.loads(path.read_text())
                seed_inventory.append({'path': str(path.relative_to(root)).replace('\\', '/'),
                    'seed': data.get('seed'), 'sha256': sha(path)})
    absent_extensions = not (root / 'runs/part1_extensions').exists()
    report = {'schema_version': 1, 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'project_root': str(root), 'registry': registry_path, 'cases': cases,
        'final_model_count': sum(c['final_model'] for c in cases),
        'loss_definition': 'Raw loss on the last logged sampled view, computed before that step update. Not EMA, not average over the training set, and not interchangeable across different objectives or datasets.',
        'primary_seed_statistics': {'part1': {'seeds': [2026], 'n_per_case': 1, 'standard_deviation': None},
            'part2': {'native_training_seeds': [0], 'n_per_case': 1, 'standard_deviation': None},
            'part3': {'seeds': [2026], 'n_per_case': 1, 'standard_deviation': None},
            'reason': 'No same-protocol independent repeated seed in the frozen release. A single observation is not evidence of zero run-to-run variance.'},
        'prepared_extensions_run_directory_absent': absent_extensions,
        'seed_inventory_actual_protocol_files': seed_inventory,
        'source_artifacts': artifacts, 'validation_commands': validation_commands,
        'compute': {'gpu_seconds': 0, 'training_modified': False, 'models_modified': False,
                    'images_rerendered': False, 'only_saved_validation_membership_and_aggregation_changed': True},
        'source_script': {'path': 'scripts/documentation_20261011/collect_training_evidence.py', 'sha256': sha(Path(__file__))}}
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'output': str(target), 'cases': len(cases), 'final_models': report['final_model_count'],
        'validation_aggregations': len(validation_commands), 'sources': len(artifacts),
        'loss_available': sum(c['final_loss']['status'] == 'AVAILABLE' for c in cases)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
