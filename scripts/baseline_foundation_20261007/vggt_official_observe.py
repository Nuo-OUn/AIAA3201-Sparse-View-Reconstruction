"""Run the unchanged native VGGT entry with read-only return-value observation.

Does not replace model, preprocessing, sampling, pose conversion or metrics.
No training or bundle adjustment. Root scheduler submission is a separate action.
"""
from __future__ import annotations
import argparse
import contextlib
import gzip
import json
import os
from pathlib import Path
import runpy
import sys
import time

from vggt_official_prepare import (ROOT, BASE, CHECKOUT, LIGHTGLUE, OVERLAY, META, RAW,
                                   COMMIT, sha, source_check, save)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, help='New relative child directory under this validation namespace')
    args = parser.parse_args()
    output = (BASE / args.output).resolve()
    if not output.is_relative_to(BASE.resolve()) or output == BASE.resolve():
        raise ValueError('Output must be a child of the validation namespace')
    if output.exists():
        raise FileExistsError('Preserve all previous GPU outputs')
    environment = json.loads((BASE / 'environment.json').read_text())
    checkpoint = json.loads((BASE / 'strict_checkpoint.json').read_text())
    images = json.loads((BASE / 'image_download.json').read_text())
    annotations = json.loads((BASE / 'native_annotations.json').read_text())
    assert all(x['status'] == 'PASS' for x in (environment, checkpoint, images, annotations))
    source_check(CHECKOUT, COMMIT)
    for row in images['files']:
        assert sha(RAW / row['name']) == row['sha256']
    weights = Path(checkpoint['checkpoint'])
    assert weights.stat().st_size == checkpoint['bytes']
    for p in (CHECKOUT / 'evaluation', CHECKOUT, LIGHTGLUE, OVERLAY):
        sys.path.insert(0, str(p))
    import numpy as np
    import torch
    assert torch.cuda.is_available(), 'GPU experiments require HPC scheduler allocation'
    assert os.environ.get('SLURM_JOB_ID'), 'Refuse unscheduled GPU execution'
    output.mkdir()
    entry = (CHECKOUT / 'evaluation/test_co3d.py').resolve()
    command = [str(entry), '--model_path', str(weights), '--co3d_dir', str(RAW),
               '--co3d_anno_dir', str(BASE / 'native_annotations'), '--seed', '0', '--debug', '--fast_eval']
    plan = json.loads((META / 'parkingmeter_plan.json').read_text())
    expected = {r['sequence']: r for r in plan['selected']}
    predeclared = {'scope': 'Official single-category interface + data subset; no matching official aggregate score',
                  'required_sequences': list(expected), 'required_frames': 60, 'required_pairs': 270,
                  'required_checks': ['all exact selected filenames and indices', 'no skipped sequences',
                                      'all native predicted tensors and pose error arrays finite',
                                      'no BA, no fallback, unchanged native entry/model/preprocessor/metrics'],
                  'no_numeric_reproduction_tolerance': 'There is no author single-category target. This cannot pass full 41-category reproduction.'}
    save(output / 'preregistered.json', predeclared)
    save(output / 'invocation.json', {'native_argv': command, 'observation': 'sys.setprofile return event only',
         'slurm_job_id': os.environ['SLURM_JOB_ID'], 'script_sha256': sha(Path(__file__)),
         'native_source_sha256': sha(entry), 'checkpoint_sha256': checkpoint['sha256'],
         'input_plan_sha256': sha(META / 'parkingmeter_plan.json'),
         'versions': {'torch': torch.__version__, 'numpy': np.__version__},
         'gpu_name': torch.cuda.get_device_name(), 'allow_tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
         'allow_tf32_cudnn': torch.backends.cudnn.allow_tf32,
         'cudnn_benchmark': torch.backends.cudnn.benchmark, 'cudnn_deterministic': torch.backends.cudnn.deterministic})
    observed = []
    aggregates = {}
    def observe(frame, event, value):
        if event != 'return' or frame.f_code.co_filename != str(entry):
            return
        state = frame.f_locals
        if frame.f_code.co_name == 'process_sequence':
            name = state['seq_name']
            if value is None or value[0] is None:
                raise ValueError(f'Native sequence unexpectedly skipped: {name}')
            expected_row = expected[name]
            ids = state['ids'].tolist()
            filenames = [str(Path(p).relative_to(RAW)) for p in state['image_names']]
            assert ids == expected_row['frame_indices'] and filenames == expected_row['filenames']
            assert not state['use_ba']
            finite = {k: bool(torch.isfinite(v).all()) for k, v in state['predictions'].items() if torch.is_tensor(v)}
            assert finite and all(finite.values())
            r, t = value
            assert len(r) == len(t) == 45 and np.isfinite(r).all() and np.isfinite(t).all()
            row = {'sequence': name, 'frame_indices': ids, 'filenames': filenames,
                   'image_shape': list(state['images'].shape), 'prediction_finite': finite,
                   'predicted_w2c': state['pred_extrinsic'].detach().cpu().tolist(),
                   'reference_w2c': state['gt_extri'].tolist(),
                   'rotation_error_deg': r.tolist(), 'translation_error_deg': t.tolist()}
            observed.append(row)
            save(output / 'sequences' / f'{name}.json', row)
        elif frame.f_code.co_name == 'main':
            for category, row in state['per_category_results'].items():
                aggregates[category] = {k: v.tolist() if hasattr(v, 'tolist') else v for k, v in row.items()}
    started = time.monotonic()
    error = None
    original_argv = sys.argv
    try:
        sys.argv = command
        with (output / 'native.log').open('x') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            sys.setprofile(observe)
            runpy.run_path(str(entry), run_name='__main__')
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        sys.setprofile(None)
        sys.argv = original_argv
        complete = error is None and {r['sequence'] for r in observed} == set(expected) and set(aggregates) == {'parkingmeter'}
        save(output / 'summary.json', {'status': 'PASS' if complete else 'FAIL', 'error': error,
             'elapsed_seconds': time.monotonic() - started, 'sequence_count': len(observed),
             'frame_count': 10 * len(observed), 'pair_count': 45 * len(observed),
             'native_per_category_results': aggregates,
             'official_reproduction': 'UNVERIFIED: this subset has no author numeric reference',
             'implementation_scope': 'Unmodified official no-BA native inference on all 6 selected parkingmeter sequences; read-only observation checks coverage/finite values.',
             'full_41_category_reproduction': 'NOT_RUN', 'source_still_clean': source_check(CHECKOUT, COMMIT)['tracked_clean']})
    if not complete:
        raise RuntimeError('Incomplete native category evaluation')


if __name__ == '__main__':
    main()
