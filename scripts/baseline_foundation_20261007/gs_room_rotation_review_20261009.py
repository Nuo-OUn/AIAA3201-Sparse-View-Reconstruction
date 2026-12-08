"""Read-only CPU localization of room step-one quaternion update differences.

No native/project training or conversion module is imported. NumPy implements
Hamilton wxyz rotation and covariance directly. Existing frozen tolerances are
reported unchanged; all additional numeric diagnostics are descriptive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009'
SOURCE = BASE / 'gs_room'
OUTPUT = BASE / 'review/gs_room_rotation_review_20261009.json'
ROLES = ('native_a', 'native_b', 'project')
PAIRS = (('native_a', 'native_b'), ('native_a', 'project'), ('native_b', 'project'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rotation(q, np):
    """Independent active Hamilton wxyz matrix, with explicit normalization."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(q).all():
        raise ValueError('Nonfinite or zero quaternion')
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    return np.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), axis=-1).reshape(q.shape[:-1] + (3, 3))


def covariance(log_scale, q, np):
    r = rotation(q, np)
    variance = np.exp(2 * np.asarray(log_scale, dtype=np.float64))
    return (r * variance[..., None, :]) @ np.swapaxes(r, -1, -2)


def stats(values, np):
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite diagnostic values')
    av = np.abs(a)
    return {'count': int(a.size), 'nonzero': int(np.count_nonzero(a)),
            'max_abs': float(av.max(initial=0)),
            'mean_abs': float(av.mean()) if a.size else 0.,
            'rms': float(np.sqrt(np.mean(a*a))) if a.size else 0.,
            'abs_percentiles_50_90_99_100': np.quantile(av, [0.5, 0.9, 0.99, 1.]).tolist() if a.size else []}


def covariance_difference(a, b, np):
    d = a - b
    per_frob = np.linalg.norm(d, axis=(-2, -1))
    reference_frob = np.linalg.norm(b, axis=(-2, -1))
    if np.any(reference_frob <= 0):
        raise ValueError('Positive covariance reference expected')
    return {'matrix_entries': stats(d, np), 'per_point_frobenius': stats(per_frob, np),
            'per_point_relative_frobenius': stats(per_frob / reference_frob, np),
            'reference': 'right covariance Frobenius norm for each matched point; descriptive only'}


def self_test(np):
    q = np.array([[1, 0, 0, 0], [1, 0, 0, 1], [2, 3, -4, 5]], dtype=float)
    r = rotation(q, np)
    assert np.allclose(r @ np.swapaxes(r, -1, -2), np.eye(3), rtol=0, atol=2e-15)
    expected = np.diag([4., 1., 9.])
    assert np.allclose(covariance(np.log([1., 2., 3.]), q[1], np), expected, rtol=0, atol=5e-15)
    c = covariance(np.log([[2., 2., 2.]] * 3), q, np)
    assert np.allclose(c, 4 * np.eye(3), rtol=0, atol=8e-15)
    assert np.array_equal(rotation(q, np), rotation(-q, np))
    g = np.array([-1e-12, 0., 1e-12])
    dp = -.001 * g / (np.abs(g) + 1e-15)
    assert dp[0] == -dp[2] and dp[1] == 0 and 0 < dp[0] < .001
    # This check only tests this independent helper's known analytical examples.
    return {'checks': 5, 'status': 'PASS_INDEPENDENT_FORMULA_UNIT_CHECKS'}


def group_and_state(capture, name):
    optimizer = capture[10]
    groups = [g for g in optimizer['param_groups'] if g.get('name') == name]
    if len(groups) != 1 or len(groups[0]['params']) != 1:
        raise ValueError('Expected one native optimizer parameter for ' + name)
    group = groups[0]
    return group, optimizer['state'].get(group['params'][0], {})


def array(tensor, np):
    if tensor.device.type != 'cpu':
        raise ValueError('CPU-only snapshots required')
    return tensor.detach().numpy().astype(np.float64)


def analyze_role(values, np):
    initial, backward, post = (values[x] for x in ('initial', 'backward', 'post'))
    ci, cb, cp = (s['gaussians'] for s in (initial, backward, post))
    q0, q1 = array(ci[5], np), array(cp[5], np)
    s0, s1 = array(ci[4], np), array(cp[4], np)
    grad = array(backward['gradients']['_rotation'], np)
    gi, si = group_and_state(ci, 'rotation')
    gb, sb = group_and_state(cb, 'rotation')
    gp, sp = group_and_state(cp, 'rotation')
    if si or sb or float(sp['step']) != 1:
        raise ValueError('Not an untouched first Adam update')
    settings = ('lr', 'betas', 'eps', 'weight_decay', 'amsgrad', 'maximize')
    if any(gi[k] != gb[k] or gi[k] != gp[k] for k in settings):
        raise ValueError('Optimizer settings changed before first update')
    if gi['weight_decay'] != 0 or gi['amsgrad'] or gi['maximize']:
        raise ValueError('Derivation requires Adam without weight decay, AMSGrad or maximize')
    if not np.array_equal(q0, array(cb[5], np)) or not np.array_equal(s0, array(cb[4], np)):
        raise ValueError('Backward snapshot parameters already changed')
    lr, eps = float(gi['lr']), float(gi['eps'])
    b1, b2 = (float(x) for x in gi['betas'])
    m_expected, v_expected = (1-b1) * grad, (1-b2) * grad**2
    m, v = array(sp['exp_avg'], np), array(sp['exp_avg_sq'], np)
    predicted = -lr * grad / (np.abs(grad) + eps)
    predicted_from_moments = -(lr / (1-b1)) * m / (np.sqrt(v) / np.sqrt(1-b2) + eps)
    actual = q1 - q0
    rounded_q = (q0 + predicted).astype(np.float32).astype(np.float64)
    c0, c1 = covariance(s0, q0, np), covariance(s1, q1, np)
    c_rotation_only = covariance(s0, q1, np)
    c_scale_only = covariance(s1, q0, np)
    isotropic = np.all(s0 == s0[:, :1], axis=1)
    identity = np.array_equal(q0, np.tile([1., 0., 0., 0.], (len(q0), 1)))
    analytic_initial = np.exp(2*s0[:, 0])[:, None, None] * np.eye(3)
    rotation_reference = np.broadcast_to(np.array([2., 3., -4., 5.]), q0.shape)
    if not isotropic.all() or not identity:
        raise ValueError('Initial isotropy/identity assumptions disproved')
    abs_grad = np.abs(grad)
    ratio = abs_grad / eps
    nonzero = abs_grad > 0
    largest = np.argsort(abs_grad.reshape(-1))[-10:][::-1]
    top = []
    for flat_index in largest:
        row, col = np.unravel_index(int(flat_index), grad.shape)
        top.append({'point_index': int(row), 'component_wxyz': 'wxyz'[col],
                    'gradient': float(grad[row, col]), 'abs_gradient_over_epsilon': float(ratio[row, col]),
                    'actual_update': float(actual[row, col]), 'float64_adam_update': float(predicted[row, col]),
                    'post_quaternion': q1[row].tolist(), 'initial_log_scales': s0[row].tolist(),
                    'post_log_scales': s1[row].tolist()})
    return {
        'point_count': len(q0),
        'initial_isotropic_log_scale_exact_count': int(isotropic.sum()),
        'initial_quaternions_exact_identity_wxyz': identity,
        'raw_quaternion_norm_initial': stats(np.linalg.norm(q0, axis=1), np),
        'raw_quaternion_norm_post': stats(np.linalg.norm(q1, axis=1), np),
        'post_log_scale_max_minus_min': stats(s1.max(axis=1)-s1.min(axis=1), np),
        'initial_covariance_vs_analytic_s2_I': covariance_difference(c0, analytic_initial, np),
        'initial_scale_with_independent_arbitrary_q_vs_s2_I': covariance_difference(covariance(s0, rotation_reference, np), analytic_initial, np),
        'optimizer_settings': {k: gi[k] for k in settings},
        'gradient': stats(grad, np),
        'gradient_w_component': stats(grad[:, 0], np),
        'gradient_xyz_components': stats(grad[:, 1:], np),
        'abs_gradient_over_epsilon_nonzero': stats(ratio[nonzero], np),
        'gradient_count_abs_above_epsilon': int(np.count_nonzero(abs_grad > eps)),
        'gradient_count_abs_at_most_epsilon_nonzero': int(np.count_nonzero(nonzero & (abs_grad <= eps))),
        'gradient_count_exact_zero': int(np.count_nonzero(~nonzero)),
        'actual_first_update': stats(actual, np),
        'float64_adam_prediction_error_actual_minus_prediction': stats(actual-predicted, np),
        'float64_saved_moments_prediction_error': stats(actual-predicted_from_moments, np),
        'float32_rounded_float64_predicted_post_error': stats(q1-rounded_q, np),
        'moment_float64_prediction_error_m': stats(m-m_expected, np),
        'moment_float64_prediction_error_v': stats(v-v_expected, np),
        'physical_covariance_total_update': covariance_difference(c1, c0, np),
        'rotation_only_at_isotropic_initial_scale': covariance_difference(c_rotation_only, c0, np),
        'rotation_effect_at_actual_anisotropic_post_scale': covariance_difference(c1, c_scale_only, np),
        'largest_gradient_examples': top,
    }, {'q0': q0, 'q1': q1, 's0': s0, 's1': s1, 'gradient': grad, 'update': actual,
        'covariance0': c0, 'covariance1': c1, 'scale_only': c_scale_only}


def run(source, output):
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('Existing CPU-only Slurm allocation required; this script does not submit jobs')
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_relative_to(BASE.resolve()) or not output.is_relative_to((BASE/'review').resolve()):
        raise ValueError('Dedicated validation namespace required')
    if output.exists():
        raise FileExistsError('Preserve prior independent output: ' + str(output))
    import numpy as np
    import torch
    torch.set_num_threads(2)
    checks = self_test(np)
    criteria_path = source/'criteria.json'
    criteria = json.loads(criteria_path.read_text())
    atol, rtol = criteria['first_tensor_abs'], criteria['first_tensor_rtol']
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError('Invalid frozen comparison tolerance')
    loaded, provenance, roles, arrays = {}, [], {}, {}
    for role in ROLES:
        loaded[role] = {}
        for phase, iteration in (('initial', 0), ('backward', 1), ('post', 1)):
            path = source/role/'observer'/f'{phase}_{iteration:04d}.pth'
            before = sha(path)
            value = torch.load(path, map_location='cpu', weights_only=False)
            if value.get('phase') != phase or value.get('iteration') != iteration or len(value['gaussians']) != 12:
                raise ValueError('Unexpected snapshot schema: '+str(path))
            if sha(path) != before:
                raise ValueError('Snapshot changed during CPU analysis')
            loaded[role][phase] = value
            provenance.append({'path': str(path), 'sha256': before, 'bytes': path.stat().st_size})
        roles[role], arrays[role] = analyze_role(loaded[role], np)
        del loaded[role]
    pairs = {}
    for left, right in PAIRS:
        a, b = arrays[left], arrays[right]
        delta = np.abs(a['q1'] - b['q1'])
        bound = atol + rtol*np.abs(b['q1'])
        nz = (a['gradient'] != 0) & (b['gradient'] != 0)
        pairs[left+'__'+right] = {
            'initial_quaternion_exact_equal': bool(np.array_equal(a['q0'], b['q0'])),
            'initial_log_scale_exact_equal': bool(np.array_equal(a['s0'], b['s0'])),
            'post_quaternion_frozen_tolerance': {'atol': atol, 'rtol': rtol, 'status': 'PASS' if (delta<=bound).all() else 'FAIL',
                                               'elements_outside_tolerance': int(np.count_nonzero(delta>bound))},
            'post_quaternion_difference': stats(a['q1']-b['q1'], np),
            'rotation_gradient_difference': stats(a['gradient']-b['gradient'], np),
            'rotation_gradient_both_nonzero_sign_disagreement': int(np.count_nonzero(nz & (np.sign(a['gradient']) != np.sign(b['gradient'])))),
            'rotation_gradient_zero_nonzero_disagreement': int(np.count_nonzero((a['gradient']==0) != (b['gradient']==0))),
            'post_scale_difference': stats(a['s1']-b['s1'], np),
            'physical_covariance_post_difference': covariance_difference(a['covariance1'], b['covariance1'], np),
            'physical_covariance_post_scale_only_difference': covariance_difference(a['scale_only'], b['scale_only'], np),
            'rotation_difference_at_fixed_left_post_scale': covariance_difference(covariance(a['s1'], a['q1'], np), covariance(a['s1'], b['q1'], np), np),
        }
    vendor = ROOT/'vendor/gaussian-splatting'
    files = [vendor/'scene/gaussian_model.py', vendor/'gaussian_renderer/__init__.py',
             vendor/'submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu',
             vendor/'submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu']
    result = {
        'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'DIAGNOSTIC_COMPLETED_FROZEN_ROTATION_GATE_RETAINED',
        'cpu_job_id': os.environ['SLURM_JOB_ID'],
        'implementation': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__),
                           'torch': str(torch.__version__), 'numpy': str(np.__version__),
                           'python': sys.version, 'project_or_native_modules_imported': False},
        'criteria': {'path': str(criteria_path), 'sha256': sha(criteria_path), 'parameter_atol': atol, 'parameter_rtol': rtol,
                     'new_acceptance_thresholds': None, 'physical_covariance_and_adam_residuals_are_descriptive': True},
        'source_evidence': [{'path': str(p), 'sha256': sha(p)} for p in files],
        'snapshots': provenance, 'formula_self_checks': checks, 'roles': roles, 'pairs': pairs,
        'mathematical_properties': [
            'For normalized q and three equal scales s, R(q) diag(s^2,s^2,s^2) R(q)^T = s^2 I exactly in real arithmetic; its q derivative is zero.',
            'For first Adam step with zero initial moments, no weight decay, no AMSGrad, delta = -lr*g/(abs(g)+eps) in real arithmetic after bias correction.',
            'Thus a nonzero gradient much larger than eps can produce an update near lr even if the absolute gradient is small.',
            'After scales become unequal, rotation changes physical covariance; initial isotropy does not prove a later rotation difference harmless.'
        ],
        'measured_vs_inferred': {
            'measured': 'Loaded initial parameters, backward gradients, saved optimizer state and first post-update parameters; independent float64 diagnostics above.',
            'conditional_explanation': 'Adam amplification is supported to the extent of the reported predicted-versus-actual residuals; it does not identify the origin of nonzero gradients.',
            'not_established': ['Exact CUDA operation producing the initial nonzero rotation gradients',
                                'Whether every observed cross-run gradient difference comes from CUDA reduction ordering or another source',
                                'A statistical distribution of native-repeat variation from a single repeat',
                                'That descriptive covariance differences are harmless for later training or rendered image quality',
                                'Long-run backend equivalence or an acceptable new tolerance']},
        'next_minimal_evidence': 'If exact origin is needed, capture upstream covariance adjoints and compare locked CUDA expression evaluation against float64 analytical derivatives; do not silently change optimizer epsilon or rotation policy.'
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        import numpy as np
        print(json.dumps(self_test(np)))
    else:
        result = run(args.source, args.output)
        print(json.dumps({'status': result['status'], 'output': str(args.output),
                          'pairs': {k: v['post_quaternion_frozen_tolerance'] for k, v in result['pairs'].items()}}, indent=2))
