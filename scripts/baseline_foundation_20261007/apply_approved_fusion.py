"""Apply only the two user-approved, exact-hash fusion patch files.

Keeps independent exclusive backups and a per-host receipt. No GPU work, jobs,
dependency updates, protocol edits, or changes to the frozen selective plan.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
PLAN_SHA = '700e254f67882bf57d245d9404a92a18325ac956133b1acc3ec975d08de7d87d'
AUTH = {'question_call_id': 'call_c4bbf70c16dd491aa1bd8604d8e3e0a3',
        'reply': '两项都批准（推荐）', 'human_user_authorized': True,
        'scope': 'Merge exactly fusion_integration.patch, reuse shared R1 RGB, and execute the frozen 36-action selective plan. Room download is separately managed; this script does not download or submit.'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def apply(host):
    plan_path = BASE / 'selective_rerun/plan.json'
    assert sha(plan_path) == PLAN_SHA
    plan = load(plan_path)
    mapping = load(BASE / 'fusion/integration_mapping.json')
    patch = ROOT / 'scripts/baseline_foundation_20261007/fusion_integration.patch'
    before = {'p4/part3/trainer.py': mapping['original_product_sha256'],
              'p4/part3/__main__.py': mapping['cli_original_sha256']}
    after = plan['required_integrated_source_sha256']
    assert set(before) == set(after)
    assert sha(patch) == mapping['integration_patch_sha256']
    for name, digest in before.items():
        assert sha(ROOT / name) == digest, 'Source changed; refusing overwrite: ' + name
    rows = subprocess.check_output(['git', 'apply', '--numstat', str(patch)], cwd=ROOT, text=True).strip().splitlines()
    assert {row.split('\t')[-1] for row in rows} == set(before)
    check = subprocess.run(['git', 'apply', '--check', str(patch)], cwd=ROOT, capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    folder = BASE / 'selective_rerun/approved_integration' / host
    folder.mkdir(parents=True, exist_ok=False)
    backups = {}
    for name, digest in before.items():
        dest = folder / 'original' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
        assert sha(dest) == digest
        backups[name] = {'path': str(dest.relative_to(ROOT)), 'sha256': digest}
    start = {'host': host, 'project_root': str(ROOT), 'started_at': datetime.now(timezone.utc).isoformat(),
             'authorization': AUTH, 'plan_sha256': PLAN_SHA, 'patch_sha256': sha(patch),
             'before_sha256': before, 'expected_after_sha256': after, 'backups': backups,
             'command': ['git', 'apply', str(patch)], 'script_sha256': sha(Path(__file__))}
    save(folder / 'started.json', start)
    for name, digest in before.items():
        assert sha(ROOT / name) == digest, 'Source changed after backup: ' + name
    run = subprocess.run(['git', 'apply', str(patch)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    for name, digest in after.items():
        assert sha(ROOT / name) == digest, 'Integrated source differs from approved plan: ' + name
        compile((ROOT / name).read_text(encoding='utf-8'), name, 'exec')
    tree = ast.parse((ROOT / 'p4/part3/trainer.py').read_text(encoding='utf-8'))
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_pseudo_index')
    context = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), 'integrated _pseudo_index', 'exec'), context)
    for count in (1, 8, 32):
        rng_a, rng_b = random.Random(2026), random.Random(2026)
        left, right = [], []
        q_left, q_right = [], []
        for i in range(1000):
            left.append(context['_pseudo_index'](q_left, count, rng_a))
            if not q_right:
                q_right.extend(range(count))
            right.append(q_right.pop(rng_b.randint(0, len(q_right) - 1)))
        assert left == right and q_left == q_right and rng_a.getstate() == rng_b.getstate()
    checks = {'exact_integrated_source_hashes': True, 'both_files_compile': True,
              'integrated_pseudo_sampler_3000_draws_independent_reference': True}
    if host == 'hpc':
        commands = [[sys.executable, '-B', '-c', 'import p4.part3.trainer; import p4.part3.__main__; print("CPU_IMPORT_PASS")'],
                    [sys.executable, '-B', '-m', 'p4.part3', '--help']]
        for argv in commands:
            result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            if '--help' in argv:
                assert '--allow-legacy-parent' in result.stdout
        checks['integrated_cpu_import_and_cli'] = True
        companion = load(BASE / 'selective_rerun/c0_reuse_receipt.json')
        bound = 0
        for name, row in companion['files'].items():
            expected = after.get(name, row['sha256'])
            assert sha(ROOT / name) == expected, 'Companion evidence changed: ' + name
            bound += 1
        for name, row in plan['inputs'].items():
            assert sha(ROOT / name) == row['sha256'], 'Frozen input changed: ' + name
        checks['C0_companion_files_rechecked'] = bound
        checks['frozen_plan_inputs_rechecked'] = len(plan['inputs'])
        checks['C0_companion_receipt_sha256'] = sha(BASE / 'selective_rerun/c0_reuse_receipt.json')
    assert sha(plan_path) == PLAN_SHA
    save(folder / 'completed.json', {**start, 'status': 'APPROVED_PATCH_INTEGRATED',
                                    'ended_at': datetime.now(timezone.utc).isoformat(),
                                    'after_sha256': {name: sha(ROOT / name) for name in after},
                                    'checks': checks, 'jobs_submitted': 0, 'old_results_modified': False})
    print(json.dumps({'status': 'APPROVED_PATCH_INTEGRATED', 'host': host, 'checks': checks}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', choices=('local', 'hpc'), required=True)
    args = parser.parse_args()
    apply(args.host)
