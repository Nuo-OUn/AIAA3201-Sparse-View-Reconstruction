"""Independent CPU input audit + read-only native 41-category VGGT observation.

No download, installation, job submission, vendor edit or score-driven retry.
fixture is offline/subset evidence only. prepare requires the finished full fetch
and freezes criteria before GPU. gpu runs the unchanged no-BA native entry once.
"""
from __future__ import annotations
import argparse
import ast
import contextlib
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import runpy
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import vggt_official_prepare as support

ROOT = support.ROOT
BASE = ROOT / 'runs/baseline_foundation_20261007/official_vggt_co3d_full_native'
FETCH = ROOT / 'runs/baseline_foundation_20261007/official_vggt_co3d_full'
RAW = ROOT / 'data/raw/official_validation/neural/co3dv2_full_quick'
ARCHIVE = ROOT / 'runs/baseline_foundation_20261007/neural_official_plan/sources/vggt-evaluation/evaluation'
ENTRY = support.CHECKOUT / 'evaluation/test_co3d.py'
REFERENCE = {'Auc_30': 89.98, 'Auc_15': 83.89, 'Auc_5': 67.45, 'Auc_3': 56.65}
sha, save = support.sha, support.save


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def jgz(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def stat(path):
    s = Path(path).stat()
    return {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def directory(label):
    need(label and all(c.isalnum() or c in '_-' for c in label), 'Unsafe evidence label')
    return BASE / label


def functions_from_source(path, names):
    tree = ast.parse(Path(path).read_text(encoding='utf8'))
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}


def categories_from_native(path):
    main = functions_from_source(path, ['main'])['main']
    assignment = next(n for n in main.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'SEEN_CATEGORIES' for t in n.targets))
    categories = ast.literal_eval(assignment.value)
    need(len(categories) == len(set(categories)) == 41, 'Official category list changed')
    return categories


def independent_annotations(raw, category):
    """Separate raw-data implementation; never imports downloader preprocessing."""
    folder = Path(raw) / category
    sequences = jgz(folder / 'sequence_annotations.jgz')
    good = {s['sequence_name'] for s in sequences if s['viewpoint_quality_score'] > 0.5}
    frames = jgz(folder / 'frame_annotations.jgz')
    lookup = {(f['sequence_name'], f['frame_number']): f for f in frames}
    subsets = read(folder / 'set_lists/set_lists_fewview_dev.json')
    result = {}
    for subset in ('train', 'test'):
        result[subset] = {}
        for sequence, number, filename in subsets[subset]:
            if sequence in good:
                view = lookup[(sequence, number)]['viewpoint']
                result[subset].setdefault(sequence, []).append({
                    'filepath': filename, 'R': view['R'], 'T': view['T'],
                    'focal_length': view['focal_length'], 'principal_point': view['principal_point']})
    return result


def native_preprocess(raw, category, output, source):
    node = functions_from_source(source, ['process_poses'])['process_poses']
    scope = {'osp': os.path, 'json': json, 'gzip': gzip}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
    output.mkdir(parents=True, exist_ok=True)
    scope['process_poses'](str(raw), category, str(output), 0.5)


def independent_w2c(row):
    import numpy as np
    rotation = np.asarray(row['R'], dtype=np.float64)
    translation = np.asarray(row['T'], dtype=np.float64)
    need(rotation.shape == (3, 3) and translation.shape == (3,), 'Invalid raw pose shape')
    # PyTorch3D columns/sign convention -> OpenCV world-to-camera.
    return np.column_stack(((rotation * np.array([-1., -1., 1.])[None, :]).T,
                            translation * np.array([-1., -1., 1.]))).tolist()


def independent_selection(annotations, categories):
    import numpy as np
    py_rng, np_rng = random.Random(0), np.random.RandomState(0)
    selected, attempts = [], []
    for category in categories:
        data = jgz(Path(annotations) / (category + '_test.jgz'))
        names = sorted(data)
        if len(names) >= 10:
            names = py_rng.sample(names, 10)
        for sequence in sorted(names):
            frames = data[sequence]
            valid = len(frames) >= 50 and not any(f['T'][0] + f['T'][1] + f['T'][2] > 1e5 for f in frames)
            attempts.append({'category': category, 'sequence': sequence, 'eligible': valid})
            if valid:
                ids = np_rng.choice(len(frames), 10, replace=False).tolist()
                poses = [independent_w2c(frames[i]) for i in ids]
                need(np.isfinite(np.asarray(poses)).all(), 'Nonfinite independent reference pose')
                selected.append({'category': category, 'sequence': sequence, 'frame_indices': ids,
                                 'filenames': [frames[i]['filepath'] for i in ids], 'reference_w2c': poses})
    return {'selected': selected, 'attempts': attempts, 'categories': categories}


def native_selection_replay(annotations, raw, source, log):
    """Execute unchanged native main plus native process_sequence prefix on CPU.

    Only CPU replay substitutes model/device services and truncates the sequence
    function immediately before RGB loading. No native file is written. The full
    native category, random.sample, eligibility, conversion and np.choice code is
    executed; returned synthetic pair errors merely let main finish its loops.
    """
    import numpy as np
    definitions = functions_from_source(source, ['main', 'set_random_seeds', 'convert_pt3d_RT_to_opencv',
                                                 'process_sequence', 'calculate_auc_np'])
    process = copy.deepcopy(definitions['process_sequence'])
    cut = next(i for i, node in enumerate(process.body) if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'images' for t in node.targets))
    need(isinstance(process.body[cut].value, ast.Call), 'Native selection cut point changed')
    process.body = process.body[:cut] + ast.parse('return _record_sample(locals())').body
    ast.fix_missing_locations(process)
    selected, attempts = [], []
    def record(state):
        selected.append({'category': state['category'], 'sequence': state['seq_name'],
                         'frame_indices': state['ids'].tolist(),
                         'filenames': [Path(p).relative_to(raw).as_posix() for p in state['image_names']],
                         'reference_w2c': state['gt_extri'].tolist()})
        return np.zeros(45), np.zeros(45)
    cuda = SimpleNamespace(is_available=lambda: False, manual_seed=lambda seed: None,
                           manual_seed_all=lambda seed: None)
    fake_torch = SimpleNamespace(cuda=cuda, float16='unused_cpu_replay_dtype', manual_seed=lambda seed: None)
    args = SimpleNamespace(debug=False, fast_eval=True, min_num_images=50, num_frames=10,
                           seed=0, use_ba=False, co3d_dir=str(raw), co3d_anno_dir=str(annotations), model_path='CPU_REPLAY_NO_MODEL')
    scope = {'os': os, 'np': np, 'gzip': gzip, 'json': json, 'random': random, 'torch': fake_torch,
             'setup_args': lambda: args, 'load_model': lambda *_args, **_kwargs: None, '_record_sample': record}
    nodes = [definitions[n] for n in ('main', 'set_random_seeds', 'convert_pt3d_RT_to_opencv', 'calculate_auc_np')] + [process]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
    original_prefix = scope['process_sequence']
    def record_attempt(*args, **kwargs):
        result = original_prefix(*args, **kwargs)
        attempts.append({'category': args[3], 'sequence': args[1], 'eligible': result[0] is not None})
        return result
    scope['process_sequence'] = record_attempt
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with Path(log).open('x', encoding='utf8') as stream, contextlib.redirect_stdout(stream):
            scope['main']()
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return {'selected': selected, 'attempts': attempts, 'categories': categories_from_native(source)}


def compare_selection(independent, native, categories):
    # A subset fixture still executes all41 native main categories, absent files
    # exercising its official FileNotFound branch; only full prepare requires41.
    need(native['selected'] == independent['selected'], 'Independent/native ordered frame or reference-pose selection differs')
    need(native['attempts'] == independent['attempts'], 'Independent/native eligibility or attempt order differs')
    need(independent['categories'] == categories, 'Independent category order differs')


def source_identity():
    env = read(support.BASE / 'environment.json')
    need(env['status'] == 'PASS', 'Existing native environment not PASS')
    actual = {'vggt': support.source_check(support.CHECKOUT, support.COMMIT),
              'lightglue': support.source_check(support.LIGHTGLUE, support.LG_COMMIT)}
    need(actual == env['sources'], 'Official checkout differs from verified environment')
    for name in ('test_co3d.py', 'preprocess_co3d.py'):
        need(sha(ARCHIVE / name) == sha(support.CHECKOUT / 'evaluation' / name), 'Archived/native source mismatch')
    return actual


def overlay_inventory():
    return {p.relative_to(support.OVERLAY).as_posix(): dict(stat(p), sha256=sha(p))
            for p in sorted(support.OVERLAY.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def install_paths():
    for p in (support.CHECKOUT / 'evaluation', support.CHECKOUT, support.LIGHTGLUE, support.OVERLAY):
        sys.path.insert(0, str(p))
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'


def prepare(label):
    from PIL import Image
    completed = read(FETCH / 'complete.json')  # Fail before creating a stage if download is unfinished.
    need(completed['status'] == 'ALL_SELECTED_INPUTS_VERIFIED', 'Full fetch is not verified')
    need(completed['plan_sha256'] == sha(FETCH / 'download_plan.json'), 'Download plan identity changed')
    # The approved fallback may have produced its immutable receipt on Windows.
    # Audit imported files at the fixed HPC locations; retain original receipt
    # paths as provenance, never reinterpret or follow foreign absolute paths.
    annotations = FETCH / 'annotations'
    plan = read(FETCH / 'download_plan.json')
    for name, digest in plan['source_sha256'].items():
        need(sha(ROOT / name) == digest, 'Download/source plan changed: ' + name)
    source = source_identity()
    categories = categories_from_native(ENTRY)
    need(categories == plan['categories'] == completed['categories'], 'Full category mismatch')
    fixture = BASE / ('offline_' + label) / 'summary.json'
    regression = read(fixture)
    need(regression['status'] == 'OFFLINE_REGRESSION_PASS_NOT_FULL_INPUT_PASS'
         and regression['script_sha256'] == sha(__file__), 'Need matching offline regression first')
    target = directory(label)
    target.mkdir(parents=True, exist_ok=False)
    input_files, annotation_audit = {}, []
    def remember(path):
        rel = path.relative_to(ROOT).as_posix()
        input_files[rel] = dict(stat(path), sha256=sha(path))
    replay = target / 'native_annotation_replay'
    with (target / 'native_preprocess.log').open('x') as stream, contextlib.redirect_stdout(stream):
        for category in categories:
            independent = independent_annotations(RAW, category)
            native_preprocess(RAW, category, replay, support.CHECKOUT / 'evaluation/preprocess_co3d.py')
            for subset in ('train', 'test'):
                name = category + '_' + subset + '.jgz'
                actual = jgz(replay / name)
                need(independent[subset] == actual == jgz(annotations / name), 'Raw/native/download annotations differ: ' + name)
                annotation_audit.append({'name': name, 'semantic_sha256': canonical(actual), 'sequences': len(actual),
                                         'native_replay_sha256': sha(replay / name), 'download_annotation_sha256': sha(annotations / name)})
                remember(annotations / name)
            for rel in ('frame_annotations.jgz', 'sequence_annotations.jgz', 'set_lists/set_lists_fewview_dev.json'):
                remember(RAW / category / rel)
    independent = independent_selection(annotations, categories)
    native = native_selection_replay(annotations, RAW, ENTRY, target / 'native_sampling_replay.log')
    compare_selection(independent, native, categories)
    stripped = [{k: row[k] for k in ('category', 'sequence', 'frame_indices', 'filenames')} for row in independent['selected']]
    downloader_selection = read(FETCH / 'selection.json')
    need(stripped == completed['selected'] == downloader_selection['selected'], 'Downloaded selection differs from independent/native replay')
    skipped = [(r['category'], r['sequence']) for r in independent['attempts'] if not r['eligible']]
    need(skipped == [(r['category'], r['sequence']) for r in completed['native_skipped']]
         == [(r['category'], r['sequence']) for r in downloader_selection['native_skipped']], 'Native skip coverage differs')
    need(all(any(r['category'] == c for r in stripped) for c in categories), 'A category has no eligible selected sequence; full41 aggregate would be incomplete')
    wanted = [name for row in stripped for name in row['filenames']]
    files = {r['name']: r for r in completed['files']}
    need(len(files) == len(completed['files']) and set(files) == set(wanted), 'Missing/duplicate/extra selected RGB receipts')
    for name in sorted(files):
        rel = PurePosixPath(name)
        need(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe RGB path')
        p = RAW / name
        need(p.is_file() and not p.is_symlink(), 'Missing/symlinked selected RGB: ' + name)
        need(p.stat().st_size == files[name]['bytes'] and sha(p) == files[name]['sha256'], 'RGB content differs from fetch receipt: ' + name)
        with Image.open(p) as image:
            image.load()
            need(image.mode == 'RGB' and min(image.size) > 0, 'Invalid RGB image')
        remember(p)
    count = len(stripped)
    need((completed['sequence_count'], completed['frame_count'], completed['pair_count']) == (count, 10*count, 45*count), 'Fetch counts differ')
    checkpoint = read(support.BASE / 'strict_checkpoint.json')
    weight = Path(checkpoint['checkpoint'])
    need(checkpoint['status'] == 'PASS' and checkpoint['strict'] and not checkpoint['missing_keys'] and not checkpoint['unexpected_keys'], 'Strict checkpoint verification missing')
    need(weight.stat().st_size == checkpoint['bytes'] and sha(weight) == checkpoint['sha256'], 'Existing checkpoint hash changed')
    overlay = overlay_inventory()
    need(overlay, 'Empty dependency overlay')
    installed_environment = read(support.BASE / 'environment.json')
    need(installed_environment['dependency_plan_sha256'] == sha(support.BASE / 'dependency_plan.json'), 'Overlay dependency plan changed')
    for p in (FETCH / 'complete.json', FETCH / 'selection.json', FETCH / 'download_plan.json',
              support.BASE / 'environment.json', support.BASE / 'strict_checkpoint.json', support.BASE / 'dependency_plan.json'):
        remember(p)
    save(target / 'selection_verified.json', independent)
    save(target / 'annotation_audit.json', annotation_audit)
    save(target / 'input_manifest.json', {'status': 'ALL41_INPUTS_CPU_VERIFIED', 'files': input_files, 'overlay': overlay,
         'weight': {'path': str(weight), **stat(weight), 'sha256': checkpoint['sha256']}, 'source': source,
         'annotations': str(annotations), 'raw_root': str(RAW), 'selected_unique_rgb_files': len(files),
         'original_fetch_receipt_declared_paths': {'raw_root': completed['raw_root'], 'annotations': completed['annotations']},
         'selection_sha256': sha(target / 'selection_verified.json'), 'annotation_audit_sha256': sha(target / 'annotation_audit.json')})
    criteria = {'frozen_before_gpu': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': sha(__file__), 'support_script_sha256': sha(support.__file__),
        'offline_regression_sha256': sha(fixture), 'input_manifest_sha256': sha(target / 'input_manifest.json'),
        'selection_sha256': sha(target / 'selection_verified.json'), 'categories': categories,
        'sequences': count, 'frames': 10*count, 'pose_pairs': 45*count, 'attempts': len(independent['attempts']),
        'native_skips': skipped, 'native_entry': str(ENTRY), 'seed': 0, 'fast_eval': True, 'debug': False,
        'use_ba': False, 'min_num_images': 50, 'num_frames': 10,
        'required': ['All41 categories in native order; every expected eligible/skipped sequence and exact selected frame order.',
                     'All selected RGB hashes audited before GPU and immutable stats rechecked at launch.',
                     'Every returned prediction tensor, predicted and GT world-to-camera pose, and all45 pair errors per sequence finite.',
                     'Per-category native errors equal concatenated observed errors; AUC recomputed independently at3,5,15,30 degrees.',
                     'Final result is the equal mean of all41 per-category AUC values and matches native main final locals.',
                     'Native process success, frozen source/checkpoint/overlay/input identity, no BA/fallback or source patch.'],
        'mathematical_ranges': {'rotation_degrees': [0,180], 'translation_degrees': [0,90], 'AUC_fraction': [0,1]},
        'numeric_consistency_tolerance': {'rtol': 0, 'atol': 1e-12},
        'author_reference': {'label': 'VGGT FF Quick', 'percent': REFERENCE,
                             'source': str(support.CHECKOUT / 'evaluation/README.md')},
        'score_acceptance_threshold': None, 'score_driven_selection_or_retry_forbidden': True,
        'verdict_rule': 'Execution/input integrity and signed reference deltas are separate. No arbitrary numerical paper-match threshold; full valid coverage alone does not prove identical author environment.',
        'maximum_gpu_seconds': 1800, 'default_gpu_seconds': 1500,
        'scope': 'Official41-category feed-forward quick validation only; no project GS protocol, held-out project RGB, training or checkpoint modification.'}
    save(target / 'criteria.json', criteria)
    print(json.dumps({'status': 'ALL41_CPU_PREPARED', 'sequences': count, 'frames': 10*count, 'pairs': 45*count,
                      'criteria_sha256': sha(target / 'criteria.json'), 'gpu_submitted': False}))


def frozen_check(label):
    target = directory(label)
    c = read(target / 'criteria.json')
    need(c['script_sha256'] == sha(__file__) and c['support_script_sha256'] == sha(support.__file__), 'Validator source changed after freeze')
    need(c['input_manifest_sha256'] == sha(target / 'input_manifest.json') and c['selection_sha256'] == sha(target / 'selection_verified.json'), 'Frozen audit files changed')
    need(c['offline_regression_sha256'] == sha(BASE / ('offline_' + label) / 'summary.json'), 'Offline regression changed')
    m = read(target / 'input_manifest.json')
    need(m['status'] == 'ALL41_INPUTS_CPU_VERIFIED' and source_identity() == m['source'], 'Pinned sources changed')
    need(m['annotation_audit_sha256'] == sha(target / 'annotation_audit.json'), 'Annotation audit changed')
    for name, row in m['files'].items():
        need(stat(ROOT / name) == {k: row[k] for k in ('bytes', 'mtime_ns')}, 'Frozen input stat changed: ' + name)
    need(overlay_inventory() == m['overlay'], 'Dependency overlay changed')
    need(stat(m['weight']['path']) == {k: m['weight'][k] for k in ('bytes','mtime_ns')}, 'Checkpoint stat changed')
    return c, m, read(target / 'selection_verified.json')


def auc(rotation, translation, threshold):
    import numpy as np
    errors = np.maximum(np.asarray(rotation), np.asarray(translation))
    need(errors.size > 0, 'Cannot compute empty AUC')
    histogram, _ = np.histogram(errors, bins=np.arange(threshold+1))
    return float(np.cumsum(histogram / float(errors.size)).mean())


class NativeObserver:
    def __init__(self, output, expected, entry, raw, invocation=None):
        self.output, self.expected, self.entry, self.raw = Path(output), expected, str(entry), Path(raw)
        self.rows, self.attempts, self.native_results = [], [], {}
        self.native_final_means = None
        self.pending_pairs = {}
        self.invocation = invocation
        self.by_key = {(r['category'],r['sequence']): r for r in expected['selected']}

    def __call__(self, frame, event, value):
        if event != 'return' or frame.f_code.co_filename != self.entry:
            return
        import numpy as np
        import torch
        state = frame.f_locals
        if frame.f_code.co_name == 'load_model' and self.invocation is not None:
            # Capture after the native entry applies its own precision flags,
            # while main's actual dtype choice is visible in the caller frame.
            runtime = {'autocast_dtype': str(frame.f_back.f_locals['dtype']),
                'float32_matmul_precision': torch.get_float32_matmul_precision(),
                'allow_tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
                'allow_tf32_cudnn': torch.backends.cudnn.allow_tf32,
                'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'num_threads': torch.get_num_threads(), 'num_interop_threads': torch.get_num_interop_threads(),
                'default_dtype': str(torch.get_default_dtype()),
                'cuda_capability': list(torch.cuda.get_device_capability()),
                'thread_environment': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                'model_load_returned_successfully': value is not None,
                'capture_point': 'native load_model return; after native precision setup; no flags changed by observer'}
            save(self.output/'invocation.json', {**self.invocation, 'effective_native_runtime':runtime})
        elif frame.f_code.co_name == 'se3_to_relative_pose_error':
            caller = frame.f_back.f_locals
            key = (caller['category'], caller['seq_name'])
            first = state['pair_idx_i1'].detach().cpu().tolist()
            second = state['pair_idx_i2'].detach().cpu().tolist()
            pairs = list(map(list,zip(first,second)))
            need(state['num_frames']==10 and pairs==[[i,j] for i in range(10) for j in range(i+1,10)], 'Native pair index coverage differs')
            need(key not in self.pending_pairs, 'Repeated native pair callback')
            self.pending_pairs[key] = {'indices':pairs, 'rotation':value[0].detach().cpu().numpy(),
                                       'translation':value[1].detach().cpu().numpy()}
        elif frame.f_code.co_name == 'process_sequence':
            key = (state['category'], state['seq_name'])
            need(len(self.attempts) < len(self.expected['attempts']), 'Extra native sequence')
            expected_attempt = self.expected['attempts'][len(self.attempts)]
            eligible = value is not None and value[0] is not None
            attempt = {'category': key[0], 'sequence': key[1], 'eligible': eligible}
            need(attempt == expected_attempt, 'Native sequence order/eligibility changed: ' + str(key))
            self.attempts.append(attempt)
            if not eligible:
                save(self.output / 'skipped' / key[0] / (key[1]+'.json'), attempt)
                return
            expected = self.by_key[key]
            ids = state['ids'].tolist()
            names = [Path(p).relative_to(self.raw).as_posix() for p in state['image_names']]
            need(ids == expected['frame_indices'] and names == expected['filenames'], 'Native frame sampling changed: ' + str(key))
            need(not state['use_ba'], 'BA is forbidden in fixed FF quick run')
            prediction = state['predictions']
            finite = {k: bool(torch.isfinite(v).all()) for k,v in prediction.items() if torch.is_tensor(v)}
            need(bool(finite) and all(finite.values()), 'Nonfinite native model prediction: ' + str(key))
            gt = np.asarray(state['gt_extri'])
            pred = state['pred_extrinsic'].detach().cpu().numpy()
            need(gt.shape == pred.shape == (10,3,4) and np.isfinite(gt).all() and np.isfinite(pred).all(), 'Invalid predicted/reference w2c')
            need(np.array_equal(gt,np.asarray(expected['reference_w2c'])), 'Native GT convention/frame order differs from CPU audit')
            r,t = map(np.asarray,value)
            need(r.shape == t.shape == (45,) and np.isfinite(r).all() and np.isfinite(t).all(), 'Invalid pair coverage/finiteness')
            need(bool(((r>=0)&(r<=180)).all()) and bool(((t>=0)&(t<=90)).all()), 'Angular error outside mathematical range')
            pair_capture = self.pending_pairs.pop(key, None)
            need(pair_capture is not None and np.array_equal(r,pair_capture['rotation'])
                 and np.array_equal(t,pair_capture['translation']), 'Metric callback/sequence return pair errors differ')
            row = {'category': key[0], 'sequence': key[1], 'frame_indices': ids, 'filenames': names,
                   'image_shape': list(state['images'].shape), 'prediction_finite': finite,
                   'predicted_w2c': pred.tolist(), 'reference_w2c': gt.tolist(),
                   'pair_indices': pair_capture['indices'],
                   'rotation_error_deg': r.tolist(), 'translation_error_deg': t.tolist()}
            self.rows.append(row)
            save(self.output / 'sequences' / key[0] / (key[1]+'.json'), row)
        elif frame.f_code.co_name == 'main':
            for category,row in state.get('per_category_results',{}).items():
                self.native_results[category] = {k: v.tolist() if hasattr(v,'tolist') else v for k,v in row.items()}
            self.native_final_means = {k: state.get('mean_AUC_'+str(t)) for k,t in [('Auc_30',30),('Auc_15',15),('Auc_5',5),('Auc_3',3)]}

    def verify(self):
        import numpy as np
        categories = self.expected['categories']
        need(not self.pending_pairs, 'Unfinished native metric callback')
        need(self.attempts == self.expected['attempts'], 'Missing attempted/skipped native sequences')
        need([(r['category'],r['sequence']) for r in self.rows] == [(r['category'],r['sequence']) for r in self.expected['selected']], 'Valid sequence coverage/order differs')
        need(list(self.native_results) == categories, 'Missing category or different category order')
        per_category = {}
        for category in categories:
            rows = [r for r in self.rows if r['category']==category]
            r = [x for row in rows for x in row['rotation_error_deg']]
            t = [x for row in rows for x in row['translation_error_deg']]
            actual = self.native_results[category]
            need(r == actual['rError'] and t == actual['tError'], 'Native category pair arrays differ from observer')
            per_category[category] = {}
            for key,threshold in [('Auc_30',30),('Auc_15',15),('Auc_5',5),('Auc_3',3)]:
                value = auc(r,t,threshold)
                need(math.isfinite(actual[key]) and 0 <= actual[key] <= 1 and abs(value-actual[key]) <= 1e-12, 'Native per-category AUC mismatch')
                per_category[category][key] = value
        means = {k: float(np.mean([per_category[c][k] for c in categories])) for k in REFERENCE}
        need(self.native_final_means is not None and all(self.native_final_means[k] is not None and abs(means[k]-self.native_final_means[k])<=1e-12 for k in means), 'Native final category-mean AUC mismatch')
        return {'per_category_auc_fraction': per_category, 'mean_auc_fraction': means,
                'mean_auc_percent': {k:v*100 for k,v in means.items()},
                'author_FF_Quick_signed_deltas_percentage_points': {k:v*100-REFERENCE[k] for k,v in means.items()}}


def child(label):
    need(bool(os.environ.get('SLURM_JOB_ID')), 'GPU evaluation requires Slurm allocation')
    c,m,selection = frozen_check(label)
    install_paths()
    import numpy as np
    import torch
    need(torch.cuda.is_available(), 'No allocated CUDA GPU')
    output = directory(label) / 'gpu'
    command = [str(ENTRY.resolve()), '--model_path', m['weight']['path'], '--co3d_dir', str(RAW),
               '--co3d_anno_dir', m['annotations'], '--seed','0','--fast_eval','--min_num_images','50','--num_frames','10']
    invocation = {'native_argv': command, 'criteria_sha256': sha(directory(label)/'criteria.json'),
         'observation': 'sys.setprofile return events only; native source and inference functions unchanged',
         'slurm_job_id': os.environ['SLURM_JOB_ID'], 'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
         'gpu_name': torch.cuda.get_device_name(), 'checkpoint_sha256': m['weight']['sha256']}
    save(output/'launch_intent.json',invocation)
    observer = NativeObserver(output, selection, ENTRY.resolve(), RAW, invocation=invocation)
    error,verified = None,None
    original_argv = sys.argv
    started = time.monotonic()
    try:
        sys.argv = command
        with (output/'native.log').open('x') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            sys.setprofile(observer)
            runpy.run_path(str(ENTRY.resolve()),run_name='__main__')
            sys.setprofile(None)
        verified = observer.verify()
        frozen_check(label)
    except BaseException as exc:
        error = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        sys.setprofile(None)
        sys.argv = original_argv
        save(output/'summary.json', {'status':'PASS' if error is None and verified is not None else 'FAIL', 'error':error,
             'elapsed_seconds':time.monotonic()-started, 'criteria_sha256':sha(directory(label)/'criteria.json'),
             'category_count':len(observer.native_results),'sequence_count':len(observer.rows),
             'frame_count':len(observer.rows)*10,'pair_count':len(observer.rows)*45,'attempts':observer.attempts,
             'native_per_category_results':observer.native_results,'native_final_mean_auc_fraction':observer.native_final_means,
             'recomputed':verified,'official_reproduction':c['verdict_rule'],'score_threshold':None})


def gpu(label, limit):
    need(bool(os.environ.get('SLURM_JOB_ID')), 'GPU evaluation requires Slurm allocation')
    c,_,_ = frozen_check(label)
    limit = limit or c['default_gpu_seconds']
    need(1<=limit<=1800, 'Whole native process must be capped at30minutes')
    output = directory(label)/'gpu'
    output.mkdir(exist_ok=False)
    command = [sys.executable,'-B',str(Path(__file__).resolve()),'--mode','child','--label',label]
    env = os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['HF_HUB_OFFLINE']='1'
    before=time.monotonic();started=datetime.now(timezone.utc).isoformat()
    with (output/'launcher_stdout.log').open('xb') as out,(output/'launcher_stderr.log').open('xb') as err:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,start_new_session=True)
        timed_out=False
        try:code=process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(process.pid,signal.SIGTERM)
            try:code=process.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);code=process.wait()
    save(output/'execution.json',{'command':command,'started_utc':started,'elapsed_seconds':time.monotonic()-before,
         'returncode':code,'timed_out':timed_out,'limit_seconds':limit,'criteria_sha256':sha(directory(label)/'criteria.json'),
         'slurm_job_id':os.environ['SLURM_JOB_ID'],'partial_evidence_retained':True})
    need(code==0 and not timed_out,'Native full evaluation failed/timed out; partial evidence retained, no automatic retry')
    need(read(output/'summary.json')['status']=='PASS','Native integrity validation failed')
    print(json.dumps({'status':'FULL41_NATIVE_INTEGRITY_PASS','summary':str(output/'summary.json')}))


def write_gzip(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt',encoding='utf8') as stream:json.dump(value,stream)


def fixture(label):
    """Real parkingmeter annotation replay + synthetic41 RNG/skip boundary suite."""
    import numpy as np
    import torch
    folder=BASE/('offline_'+label)
    folder.mkdir(parents=True,exist_ok=False)
    entry=ENTRY if ENTRY.exists() else ARCHIVE/'test_co3d.py'
    preprocess=entry.parent/'preprocess_co3d.py'
    env=read(support.BASE/'environment.json')
    for p in [entry,preprocess]:
        need(sha(p)==env['sources']['vggt']['files']['evaluation/'+p.name],'Offline native source identity mismatch')
    categories=categories_from_native(entry)
    raw=folder/'synthetic_raw';anno=folder/'synthetic_native_annotations'
    for category in categories:
        sequences=[];frames=[];subsets={'train':[],'test':[]}
        for number in range(15):
            name=f'seq_{number:02d}';quality=[.5,.49,.51][min(number,2)]
            sequences.append({'sequence_name':name,'viewpoint_quality_score':quality})
            count=49 if number==2 else 50+number
            for i in range(count):
                frames.append({'sequence_name':name,'frame_number':i,'viewpoint':{
                    'R':np.eye(3).tolist(),'T':[0.,0.,1e6 if number==3 and i==0 else float(i+1)],
                    'focal_length':[1.,1.],'principal_point':[0.,0.]}})
            order=list(range(count))[::-1] if number%2 else list(range(count))
            for i in order:subsets['test'].append([name,i,f'{category}/{name}/images/{i:04d}.jpg'])
            subsets['train'].append([name,0,f'{category}/{name}/images/0000.jpg'])
        write_gzip(raw/category/'sequence_annotations.jgz',sequences)
        write_gzip(raw/category/'frame_annotations.jgz',frames)
        save(raw/category/'set_lists/set_lists_fewview_dev.json',subsets)
        independent=independent_annotations(raw,category)
        with contextlib.redirect_stdout(io.StringIO()):native_preprocess(raw,category,anno,preprocess)
        need(all(independent[s]==jgz(anno/(category+'_'+s+'.jgz')) for s in ['train','test']),'Synthetic raw/preprocess mismatch')
    independent=independent_selection(anno,categories)
    native=native_selection_replay(anno,raw,entry,folder/'synthetic_native_replay.log')
    compare_selection(independent,native,categories)
    need(any(not a['eligible'] for a in native['attempts']),'Fixture failed to exercise native skips')
    # A per-category reset must change the sample: catches accidental RNG reset.
    reset=[r for c in categories for r in independent_selection(anno,[c])['selected']]
    need(reset!=independent['selected'],'Fixture failed to detect category RNG reset')
    altered=copy.deepcopy(native);altered['selected'][0]['frame_indices'].reverse()
    rejected=False
    try:compare_selection(independent,altered,categories)
    except ValueError:rejected=True
    need(rejected,'Sampling validator failed to reject wrong frame order')
    parking={'status':'NOT_AVAILABLE_NO_DOWNLOAD'}
    parking_raw=ROOT/'data/raw/official_validation/neural/co3dv2_metadata'
    if (parking_raw/'parkingmeter/frame_annotations.jgz').exists():
        pin=independent_annotations(parking_raw,'parkingmeter');pout=folder/'parkingmeter_native_annotations'
        with contextlib.redirect_stdout(io.StringIO()):native_preprocess(parking_raw,'parkingmeter',pout,preprocess)
        need(all(pin[s]==jgz(pout/('parkingmeter_'+s+'.jgz')) for s in ['train','test']),'Real parkingmeter raw annotation mismatch')
        psel=independent_selection(pout,['parkingmeter'])
        pnative=native_selection_replay(pout,parking_raw,entry,folder/'parkingmeter_native_replay.log')
        compare_selection(psel,pnative,['parkingmeter'])
        previous=read(support.META/'parkingmeter_plan.json')
        need([{k:r[k] for k in ['sequence','frame_indices','filenames']} for r in psel['selected']]
             ==[{k:r[k] for k in ['sequence','frame_indices','filenames']} for r in previous['selected']], 'Real parkingmeter differs from previous independent plan')
        parking={'status':'REAL_SUBSET_PASS','sequences':len(psel['selected']),'frames':len(psel['selected'])*10}
    # Exercise observer acceptance, raw pose checks and category-mean arithmetic
    # without model inference. Synthetic callback state has one valid sequence.
    row=independent['selected'][0];expected={'categories':[row['category']],'selected':[row],
        'attempts':[{'category':row['category'],'sequence':row['sequence'],'eligible':True}]}
    observer=NativeObserver(folder/'observer_fixture',expected,entry,raw)
    errors=np.linspace(.1,44.,45)
    state={'category':row['category'],'seq_name':row['sequence'],'ids':np.array(row['frame_indices']),
        'image_names':[str(raw/p) for p in row['filenames']],'use_ba':False,'predictions':{'depth':torch.ones(10,4,4)},
        'gt_extri':np.array(row['reference_w2c']),'pred_extrinsic':torch.tensor(row['reference_w2c']),
        'images':torch.ones(10,3,4,4)}
    frame=SimpleNamespace(f_code=SimpleNamespace(co_filename=str(entry),co_name='process_sequence'),f_locals=state)
    pairs=torch.combinations(torch.arange(10),2)
    metric_frame=SimpleNamespace(f_code=SimpleNamespace(co_filename=str(entry),co_name='se3_to_relative_pose_error'),
        f_locals={'num_frames':10,'pair_idx_i1':pairs[:,0],'pair_idx_i2':pairs[:,1]},f_back=frame)
    observer(metric_frame,'return',(torch.from_numpy(errors),torch.from_numpy(errors)))
    observer(frame,'return',(errors,errors))
    values={k:auc(errors,errors,t) for k,t in [('Auc_30',30),('Auc_15',15),('Auc_5',5),('Auc_3',3)]}
    mainstate={'per_category_results':{row['category']:{'rError':errors,'tError':errors,**values}},
               **{'mean_AUC_'+k.split('_')[1]:v for k,v in values.items()}}
    observer(SimpleNamespace(f_code=SimpleNamespace(co_filename=str(entry),co_name='main'),f_locals=mainstate),'return',None)
    observer.verify()
    observer.native_final_means['Auc_30']+=.01
    rejected_mean=False
    try:observer.verify()
    except ValueError:rejected_mean=True
    need(rejected_mean,'Observer failed to reject wrong final category mean')
    save(folder/'summary.json',{'status':'OFFLINE_REGRESSION_PASS_NOT_FULL_INPUT_PASS','script_sha256':sha(__file__),
        'native_entry_sha256':sha(entry),'native_preprocess_sha256':sha(preprocess),'synthetic_categories':41,
        'synthetic_attempts':len(native['attempts']),'synthetic_valid_sequences':len(native['selected']),
        'synthetic_skips':sum(not a['eligible'] for a in native['attempts']), 'raw_annotation_exact_semantic_match':True,
        'native_AST_and_independent_continuous_RNG_exact_match':True,'category_rng_reset_detected':True,
        'wrong_frame_order_rejected':rejected,'synthetic_observer_pass':True,'wrong_final_mean_rejected':rejected_mean,
        'parkingmeter':parking,'gpu_seconds':0,'model_loaded':False,'downloads':0,'full41_real_inputs':'NOT_YET_VERIFIED'})
    print(json.dumps(read(folder/'summary.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['fixture','prepare','check','gpu','child'],required=True)
    parser.add_argument('--label',default='v1')
    parser.add_argument('--time-limit-seconds',type=int)
    args=parser.parse_args();directory(args.label)
    if args.mode=='fixture':fixture(args.label)
    elif args.mode=='prepare':prepare(args.label)
    elif args.mode=='check':frozen_check(args.label);print('FROZEN_CHECK_PASS')
    elif args.mode=='gpu':gpu(args.label,args.time_limit_seconds)
    else:child(args.label)
