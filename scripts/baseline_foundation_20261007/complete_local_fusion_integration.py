"""Finish exact approved bytes after Windows git apply's CRLF conversion."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / 'runs/baseline_foundation_20261007/selective_rerun/approved_integration/local'
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
hash_bytes = lambda b: hashlib.sha256(b).hexdigest()
sha = lambda p: hash_bytes(Path(p).read_bytes())


def main():
    receipt = load(FOLDER / 'started.json')
    plan = ROOT / 'runs/baseline_foundation_20261007/selective_rerun/plan.json'
    assert sha(plan) == receipt['plan_sha256']
    normalization = {}
    for name, expected in receipt['expected_after_sha256'].items():
        data = (ROOT / name).read_bytes()
        normalized = data.replace(b'\r\n', b'\n')
        assert hash_bytes(normalized) == expected, 'Not purely CRLF variation; refusing: ' + name
        backup = FOLDER / 'git_apply_crlf_intermediate' / name
        backup.parent.mkdir(parents=True, exist_ok=True)
        with backup.open('xb') as handle:
            handle.write(data)
        normalization[name] = {'intermediate_sha256': hash_bytes(data), 'crlf_count': data.count(b'\r\n'),
                               'intermediate_backup': str(backup.relative_to(ROOT)),
                               'approved_LF_sha256': expected}
    for name, expected in receipt['expected_after_sha256'].items():
        data = (ROOT / name).read_bytes()
        assert hash_bytes(data) == normalization[name]['intermediate_sha256']
        normalized = data.replace(b'\r\n', b'\n')
        assert hash_bytes(normalized) == expected
        (ROOT / name).write_bytes(normalized)
        assert sha(ROOT / name) == expected
        compile(normalized, name, 'exec')
    tree = ast.parse((ROOT / 'p4/part3/trainer.py').read_text(encoding='utf-8'))
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_pseudo_index')
    context = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), 'integrated _pseudo_index', 'exec'), context)
    for count in (1, 8, 32):
        left, right, q1, q2 = [], [], [], []
        first, second = random.Random(2026), random.Random(2026)
        for i in range(1000):
            left.append(context['_pseudo_index'](q1, count, first))
            if not q2:
                q2.extend(range(count))
            right.append(q2.pop(second.randint(0, len(q2) - 1)))
        assert left == right and q1 == q2 and first.getstate() == second.getstate()
    argv = [r'D:\Anaconda\python.exe', '-B', '-c', 'import p4.part3.trainer; import p4.part3.__main__; print("CPU_IMPORT_PASS")']
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cli = subprocess.run([r'D:\Anaconda\python.exe', '-B', '-m', 'p4.part3', '--help'], cwd=ROOT, capture_output=True, text=True)
    assert cli.returncode == 0 and '--allow-legacy-parent' in cli.stdout, cli.stderr
    final = {**receipt, 'status': 'APPROVED_PATCH_INTEGRATED', 'ended_at': datetime.now(timezone.utc).isoformat(),
             'after_sha256': {name: sha(ROOT / name) for name in receipt['expected_after_sha256']},
             'checks': {'exact_integrated_source_hashes': True, 'both_files_compile': True,
                        'integrated_pseudo_sampler_3000_draws_independent_reference': True,
                        'integrated_cpu_import_and_cli': True},
             'line_ending_correction': normalization, 'correction_script_sha256': sha(Path(__file__)),
             'correction_command': ['python', '-B', str(Path(__file__).relative_to(ROOT))],
             'jobs_submitted': 0, 'old_results_modified': False}
    with (FOLDER / 'completed.json').open('x', encoding='utf-8') as handle:
        json.dump(final, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'status': final['status'], 'host': 'local', 'checks': final['checks']}))


if __name__ == '__main__':
    main()
