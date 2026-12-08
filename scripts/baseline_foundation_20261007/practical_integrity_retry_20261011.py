"""Integrity retry: preserve raw Git diff and compare HEAD blob bytes independently.

This is an integrity/release check, not a new scientific protocol or a claim of
numerical equivalence. It never trains, downloads, modifies a model or submits GPU
work. Run both jobs once; interpret their receipts together after completion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
OUT = ROOT / 'runs/baseline_practical_closure_20261011/integrity_retry_v2'
OLD = ROOT / 'runs/baseline_v1_evaluation_20261008'
SCRIPT = Path(__file__).resolve()
SH = SCRIPT.parent / 'practical_integrity_retry_20261011.sh'
sys.path.insert(0, str(ROOT))


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def core_paths():
    paths = list((ROOT / 'p4').rglob('*.py'))
    paths += list((ROOT / 'configs').rglob('*.json'))
    paths += list((ROOT / 'tests').glob('*.py'))
    paths += [SCRIPT.parent / name for name in ['test_content_disjoint_protocol.py', 'test_validation_protocol.py']]
    paths += [SCRIPT, SH, ROOT / 'scripts/runtime.sh', ROOT / 'scripts/part2_native.py']
    return sorted(set(paths))


def prepare():
    require(not OUT.exists(), 'Use a new namespace; preserve previous closure artifacts')
    source = {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in core_paths()}
    save(OUT / 'plan.json', {
        'created_beijing': stamp(),
        'authorization': '2026-10-11: practical baselines need reliable implementation/protocols and plausible reference performance, not exact numerical identity; submit independent checks together and integrate when user returns.',
        'acceptance_change': 'Practical usability is assessed separately from historical strict numerical-equivalence verdicts. No post-hoc numeric PASS threshold is invented.',
        'unchanged': ['scientific protocols', 'old results', 'training code', 'weights', 'dependencies', 'checkpoints', 'strict-test historical verdicts'],
        'jobs': {
            'integrity': {'scope': 'Pinned sources, weights, source receipts, CPU regression tests, reproducible source snapshot', 'compute_minutes': [3, 8]},
        },
        'criteria': {'hashes': 'Exact SHA256 equality against the recorded evidence',
                     'aggregation': 'Exact filenames, saved frame rows and means against the approved36-case table',
                     'regression': 'All selected existing CPU regression tests pass',
                     'scope': 'i3dgs default online endpoint is not converged offline quality; GeoQuery is the declared project adaptation; COLMAP Re10k low score is retained',
                     'no_claim': 'No new statistical equivalence, universal robustness, fresh blind test or C2 superiority claim'},
        'budget': {'gpu_seconds': 0, 'new_paid_CNY': 0, 'large_download_bytes': 0,
                   'jobs': 1, 'cpus_each': 2, 'wall_minutes_each': 15, 'automatic_retry': False},
        'source_sha256': source,
        'prior_result_index_sha256': sha(OLD / 'index.json'),
        'integration': 'Wait for both terminal receipts; user requested later combined interpretation.',
    })
    print(json.dumps({'status': 'PREPARED', 'path': str(OUT), 'files': len(source)}))


class Binder:
    def __init__(self):
        self.files = {}

    def bind(self, path, expected=None, role='evidence'):
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        # Keep stable project-relative paths rather than resolving SSD symlinks.
        key = str(p.relative_to(ROOT)).replace('\\', '/')
        stat = p.stat()
        if key not in self.files:
            self.files[key] = {'sha256': sha(p), 'bytes': stat.st_size,
                               'mtime_ns': stat.st_mtime_ns, 'roles': []}
        rec = self.files[key]
        require(stat.st_size == rec['bytes'] and stat.st_mtime_ns == rec['mtime_ns'], 'Input changed during check: ' + key)
        if expected is not None:
            require(rec['sha256'] == expected, 'SHA256 drift: ' + key)
        if role not in rec['roles']:
            rec['roles'].append(role)
        return rec


def command(args, folder, label):
    started = time.monotonic()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
    result = subprocess.run(args, cwd=ROOT, env=env, text=True, capture_output=True, timeout=600)
    save(folder / (label + '.json'), {'command': args, 'returncode': result.returncode,
          'seconds': time.monotonic() - started, 'stdout': result.stdout, 'stderr': result.stderr})
    require(result.returncode == 0, 'Command failed; see ' + label + '.json')
    return {'name': label, 'seconds': time.monotonic() - started}


def integrity(folder, binder):
    print('Checking source versions and existing source receipts', flush=True)
    vendors = {str(ROOT / 'vendor' / name): entry['commit']
               for name, entry in read(ROOT / 'configs/vendor-lock.json').items()}
    cfg2 = read(ROOT / 'configs/part2.json')
    vendors.update({str(ROOT / x['path']): x['commit'] for x in cfg2['sources'].values()})
    vendors.update({str(ROOT / 'vendor/i3dgs' / name): commit for name, commit in cfg2['submodules'].items()})
    geo = read(ROOT / 'configs/part3.json')['geoquery']
    vendors[str(ROOT / geo['vendor'])] = geo['commit']
    versions = []
    for path, expected in vendors.items():
        commit = subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'], text=True).strip()
        diff = subprocess.check_output(['git', '-C', path, 'diff', '--binary', 'HEAD'], text=True)
        require(commit == expected, 'Vendor commit changed: ' + path)
        # Git's dirty bit is not a content comparison across mount/index settings.
        # Preserve the exact diff, then independently hash every available HEAD
        # blob. Missing files and altered bytes still fail. Uninitialized gitlinks
        # are explicit; every actually used configured submodule is checked above.
        tree = subprocess.check_output(['git', '-C', path, 'ls-tree', '-r', '-z', 'HEAD'])
        mismatches, links = [], []
        files_checked = 0
        for record in tree.split(b'\0'):
            if not record:
                continue
            meta, rawname = record.split(b'\t', 1)
            filemode, kind, digest = meta.decode().split()
            name = os.fsdecode(rawname)
            local = Path(path) / name
            if kind == 'commit':
                if (local / '.git').exists():
                    head = subprocess.check_output(['git', '-C', str(local), 'rev-parse', 'HEAD'], text=True).strip()
                    links.append({'path': name, 'head': head, 'expected': digest, 'initialized': True})
                    if head != digest:
                        mismatches.append({'path': name, 'reason': 'changed submodule HEAD', 'actual': head, 'expected': digest})
                else:
                    links.append({'path': name, 'expected': digest, 'initialized': False})
                continue
            if filemode == '120000' and local.is_symlink():
                data = os.fsencode(os.readlink(local))
            elif local.is_file():
                data = local.read_bytes()
            else:
                mismatches.append({'path': name, 'reason': 'missing HEAD blob'})
                continue
            actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
            files_checked += 1
            if actual != digest:
                mismatches.append({'path': name, 'reason': 'changed bytes', 'actual': actual, 'expected': digest})
        record = {'path': str(Path(path).relative_to(ROOT)), 'commit': commit,
                  'raw_git_diff': diff, 'tracked_content_checked': files_checked,
                  'tracked_content_mismatches': mismatches, 'submodules': links,
                  'git_version': subprocess.check_output(['git', '--version'], text=True).strip()}
        save(folder / 'source_comparisons' / (Path(path).name + '_' + hashlib.sha256(path.encode()).hexdigest()[:8] + '.json'), record)
        require(not mismatches, 'Actual tracked content or submodule change: ' + path)
        versions.append(record)
    neural = read(BASE / 'neural/preflight.json')
    for p, digest in neural['project_sha256'].items():
        binder.bind(p, digest, 'validated_neural_source')
    print('Rehashing frozen weights; CPU only, no downloads', flush=True)
    for case in neural['cases']:
        identity = case['identity']
        binder.bind(identity['checkpoint'], identity['checkpoint_sha256'], 'neural_weight')
        for p, digest in identity['official_code_sha256'].items():
            binder.bind(p, digest, 'official_neural_source')
    for group in ['i3dgs', 'geoquery']:
        receipt = ROOT / 'weights' / group / 'verified.json'
        binder.bind(receipt, role='weight_source_receipt')
        for f in read(receipt)['files']:
            binder.bind(f['path'], f['sha256'], 'verified_weight_or_model_config')
    # The approved repair receipt binds the production training/evaluation code.
    repair = read(BASE / 'selective_rerun/postrun_v3/summary.json')
    for p, rec in repair['evidence_files'].items():
        if p.startswith(('p4/', 'configs/')):
            binder.bind(p, rec['sha256'], 'approved_repair_source')
    tests = []
    for pattern in ['test_geometry.py', 'test_data.py', 'test_initialize.py',
                    'test_evaluate.py', 'test_train_adapter.py', 'test_part2.py',
                    'test_part2_runtime.py', 'test_part3.py']:
        print('CPU regression:', pattern, flush=True)
        tests.append(command([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern],
                             folder / 'tests', Path(pattern).stem))
    for name in ['test_content_disjoint_protocol.py', 'test_validation_protocol.py']:
        tests.append(command([sys.executable, '-B', str(SCRIPT.parent / name)], folder / 'tests', Path(name).stem))
    snapshot = folder / 'source_snapshot.tar.gz'
    with tarfile.open(snapshot, 'x:gz') as archive:
        for p in core_paths():
            binder.bind(p, role='frozen_source')
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    # Metadata only; no import, installation or dependency changes.
    packages = command([sys.executable, '-B', '-m', 'pip', 'list', '--format=json', '--disable-pip-version-check'],
                       folder, 'environment_packages')
    part2_packages = command([str(ROOT / cfg2['environment']['path'] / 'bin/python'), '-B', '-m',
                             'pip', 'list', '--format=json', '--disable-pip-version-check'],
                            folder, 'part2_environment_packages')
    save(folder / 'vendor_versions.json', versions)
    return {'vendor_repositories': len(versions), 'regression_suites': len(tests),
            'tests': tests, 'environment_snapshot': packages,
            'part2_environment_snapshot': part2_packages,
            'source_snapshot_sha256': sha(snapshot), 'historical_numerical_FAILs_overwritten': False}


def results(folder, binder):
    from p4.evaluation_protocol import POLICY, VALIDATION_POLICY, verify_policy_sources

    old_index = read(OLD / 'index.json')
    require(len(old_index['cases']) == 36, 'Expected36 frozen result groups')
    for policy_path, split in [(POLICY, 'test'), (VALIDATION_POLICY, 'validation')]:
        binder.bind(policy_path, role='approved_data_protocol')
        policy = read(policy_path)
        for scene, scope in policy['scenes'].items():
            verify_policy_sources(scene, ROOT / 'data/prepared' / scene, policy_path)
            for name, digest in scope[split + '_processed_sha256'].items():
                binder.bind(ROOT / 'data/prepared' / scene / split / 'images' / name, digest, split + '_RGB')
    print('Revalidating all2181 approved repair evidence files', flush=True)
    repair_path = BASE / 'selective_rerun/postrun_v3/summary.json'
    binder.bind(repair_path, role='approved_pairing_repair')
    repair = read(repair_path)
    require(repair['status'] == 'PASS_SCOPED_SELECTIVE_REPAIR_ACCEPTANCE', 'Approved repair has not passed')
    for p, rec in repair['evidence_files'].items():
        binder.bind(p, rec['sha256'], 'C1_C2_lineage_evidence')
    cases = []
    for i, case in enumerate(old_index['cases']):
        source = ROOT / case['source_case']
        old_summary = ROOT / case['summary_path']
        published = read(old_summary)
        binder.bind(old_summary, role='old_published_result')
        binder.bind(source / 'summary.json', published['source_summary_sha256'], 'source_evaluation')
        binder.bind(source / 'per_frame.json', published['source_per_frame_sha256'], 'source_metrics')
        native = read(source / 'summary.json')
        model_inputs = native['inputs']
        for p, digest in model_inputs.get('implementation_sha256', {}).items():
            binder.bind(p, digest, 'evaluation_source')
        part = case['source_case'].split('/')[1]
        scene = case['scene']
        extra = {}
        if part == 'part2':
            model_root = source.parent.parent
            manifest = read(model_root / 'input_manifest.json')
            binder.bind(model_root / 'input_manifest.json', role='i3dgs_training_input')
            require(manifest['split'] == 'train' and manifest['reference_poses_used'] is False,
                    'i3dgs input protocol changed')
            for f in manifest['frames']:
                require(f['split'] == 'train', 'Non-training i3dgs input')
                binder.bind(ROOT / 'data/prepared' / scene / 'train/images' / f['name'], f['sha256'], 'training_RGB')
            for p, digest in model_inputs['native_model_sha256'].items():
                binder.bind(model_root / 'model' / p, digest, 'evaluated_native_model')
            extra = {'input_frames': len(manifest['frames']), 'setting': manifest['setting'],
                     'protocol_role': 'strict_train_RGB_default_online_endpoint',
                     'not_a_converged_offline_comparator': True,
                     'held_out_exposure_fit': native.get('held_out_exposure_fit')}
            require(native.get('held_out_exposure_fit') is False, 'Unexpected held-out exposure fitting')
        else:
            model_root = source.parents[2]
            protocol = read(model_root / 'training_protocol.json')
            status = read(model_root / 'training_status.json')
            binder.bind(model_root / 'training_protocol.json', role='training_protocol')
            binder.bind(model_root / 'training_status.json', role='training_completion')
            require(status['status'] == 'complete', 'Training is not complete')
            require(protocol['protocol_hash'] == model_inputs['training_protocol_hash'], 'Model/protocol linkage differs')
            ply = model_root / 'point_cloud' / ('iteration_' + str(model_inputs['iteration'])) / 'point_cloud.ply'
            binder.bind(ply, model_inputs['ply_sha256'], 'evaluated_Gaussians')
            for f in protocol.get('frames', []):
                binder.bind(ROOT / 'data/prepared' / scene / 'train/images' / f['name'], f['sha256'], 'training_RGB')
            extra = {'iteration': model_inputs['iteration'], 'protocol_hash': protocol['protocol_hash'],
                     'training_status': status['status'], 'seed': protocol['seed'],
                     'optimizer_updates_in_stage': status.get('optimizer_updates'),
                     'protocol_role': 'initializer_pipeline_comparison' if part == 'part1' else 'paired_project_GeoQuery_adaptation'}
        target = folder / 'tables' / case['source_case'].removeprefix('runs/')
        print('Frozen aggregation', i + 1, '/36:', case['source_case'], flush=True)
        command([sys.executable, '-B', '-m', 'p4.baseline_results', '--source', str(source), '--output', str(target)],
                folder / 'commands', f'aggregate_{i:02d}')
        rebuilt = read(target / 'summary.json')
        require(rebuilt['metrics'] == case['metrics'] == published['metrics'], 'Published metric mean drift')
        require(rebuilt['test_names'] == published['test_names'], 'Published membership drift')
        require(read(target / 'per_frame.json') == read(old_summary.with_name('per_frame.json')), 'Published per-frame drift')
        cases.append({**case, 'verified_summary_path': str((target / 'summary.json').relative_to(ROOT)),
                      'verification': 'PASS_EXACT_OLD_MEMBERSHIP_AND_METRICS', **extra})
    save(folder / 'index.json', {'status': 'PASS36_INTEGRITY_NOT_A_CROSS_PROTOCOL_RANKING', 'cases': cases,
                                'old_index_sha256': sha(OLD / 'index.json'), 'gpu_seconds': 0})
    return {'case_count': len(cases), 'paired_repair_evidence_files': len(repair['evidence_files']),
            'official_reproduction_results_mixed_into_project_table': False,
            'old_metrics_changed': False, 'training_or_rendering_performed': False}


def run(mode):
    require(os.environ.get('SLURM_JOB_ID'), 'Run this CPU verification in an HPC allocation')
    require(not os.environ.get('SLURM_JOB_GPUS'), 'This verification does not need a GPU allocation')
    plan = read(OUT / 'plan.json')
    folder = OUT / mode
    folder.mkdir(parents=True, exist_ok=False)
    binder = Binder()
    started = time.monotonic()
    save(folder / 'started.json', {'job_id': os.environ['SLURM_JOB_ID'], 'beijing': stamp(), 'mode': mode,
                                 'plan_sha256': sha(OUT / 'plan.json'), 'command': sys.argv})
    try:
        for p, digest in plan['source_sha256'].items():
            binder.bind(p, digest, 'submission_frozen_source')
        binder.bind(OLD / 'index.json', plan['prior_result_index_sha256'], 'approved36_case_index')
        detail = integrity(folder, binder) if mode == 'integrity' else results(folder, binder)
        save(folder / 'files.json', binder.files)
        receipt = {'status': 'PASS_CPU_CLOSURE_CHECKS', 'mode': mode, 'job_id': os.environ['SLURM_JOB_ID'],
                   'completed_beijing': stamp(), 'wall_seconds': time.monotonic() - started,
                   'files_verified': len(binder.files), 'bytes_hashed': sum(x['bytes'] for x in binder.files.values()),
                   'file_manifest_sha256': sha(folder / 'files.json'), 'gpu_seconds': 0, 'new_CNY': 0,
                   'detail': detail, 'requires_combined_interpretation': True}
        save(folder / 'completed.json', receipt)
        print(json.dumps(receipt, ensure_ascii=False))
    except Exception:
        save(folder / 'failure.json', {'status': 'FAILED_INCOMPLETE_CLOSURE', 'mode': mode,
             'job_id': os.environ['SLURM_JOB_ID'], 'wall_seconds': time.monotonic() - started,
             'traceback': traceback.format_exc(), 'old_artifacts_modified': False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'integrity'])
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    else:
        run(args.mode)


if __name__ == '__main__':
    main()
