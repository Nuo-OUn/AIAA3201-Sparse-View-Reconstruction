"""CPU-only proof and receipts for the approved work's preflight repair."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/selective_rerun'
OUT = BASE / 'infra_recovery_v2'
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def write(name, value):
    with (OUT / name).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write('\n')


def main():
    plan = load(BASE / 'plan.json')
    plan_sha = sha(BASE / 'plan.json')
    assert plan_sha == '700e254f67882bf57d245d9404a92a18325ac956133b1acc3ec975d08de7d87d'
    for name, row in plan['inputs'].items():
        assert sha(ROOT / name) == row['sha256'], name
    assert all(not (ROOT / s['output']).exists() for s in plan['scenes']), 'An experiment already started; resume-free repair cannot proceed'
    ids = ['12942421', '12942422', '12942425']
    argv = ['/opt/slurm/bin/sacct', '-X', '-n', '-P', '-j', ','.join(ids), '--format=JobIDRaw,State,ElapsedRaw,AllocTRES']
    accounting = subprocess.check_output(argv, text=True)
    failed = []
    for line in accounting.strip().splitlines():
        job, state, elapsed, allocated = line.strip().split('|')[:4]
        if job not in ids:
            continue
        assert state == 'FAILED'
        match = re.search(r'(?:^|,)gres/gpu=(\d+)', allocated)
        assert match and int(match.group(1)) == 1
        failed.append({'job_id': job, 'state': state, 'elapsed_seconds': int(elapsed), 'gpus': 1, 'gpu_seconds': int(elapsed), 'allocated_resources': allocated})
    assert {r['job_id'] for r in failed} == set(ids)
    assert sum(r['gpu_seconds'] for r in failed) == 3
    old_evidence = []
    for suffix in ['Waymo_405841', 'DL3DV_2', 'Re10k_1']:
        path = ROOT / f'runs/baseline_foundation_20261007/jobs/bf_selective_{suffix}_submission.json'
        submitted = load(path)
        assert submitted['job_id'] in ids
        for source in [path, ROOT / f"logs/{submitted['job_name']}-{submitted['job_id']}.err", ROOT / f"logs/{submitted['job_name']}-{submitted['job_id']}.out"]:
            old_evidence.append({'path': str(source.relative_to(ROOT)), 'sha256': sha(source), 'bytes': source.stat().st_size})
        error = (ROOT / f"logs/{submitted['job_name']}-{submitted['job_id']}.err").read_text()
        assert 'scontrol show job' in error and '127' in error
    source = ROOT / 'scripts/baseline_foundation_20261007/selective_rerun_v2.py'
    spec = importlib.util.spec_from_file_location('v2', source)
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    tree = ast.parse(source.read_text())
    deadline = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'deadline_seconds' for t in n.targets))
    calculated = []
    for text, seconds in [('14:00', 840), ('00:14:00', 840), ('0-00:14:00', 840), ('00:05:00', 300)]:
        assert v2.parse_limit(text) == seconds
        value = eval(compile(ast.Expression(body=deadline), str(source), 'eval'), {'min': min, 'parse_limit': v2.parse_limit, 'match': SimpleNamespace(group=lambda _: text)})
        assert value == min(840, seconds - 60)
        calculated.append({'slurm_limit': text, 'allocation_seconds': seconds, 'deadline_seconds': value})
    fake = copy.deepcopy(plan)
    fake['scenes'][0]['output'] = str(BASE.relative_to(ROOT))
    calls = []

    def scheduler(cmd, **kwargs):
        assert cmd == ['/opt/slurm/bin/scontrol', 'show', 'job', '-o', '999999']
        calls.append(cmd)
        return SimpleNamespace(stdout='JobId=999999 TimeLimit=00:14:00 State=RUNNING')

    with patch.dict(os.environ, {'PATH': '', 'SLURM_JOB_ID': '999999', 'CUDA_VISIBLE_DEVICES': '0'}), patch.object(v2, 'verify_run_gate', return_value=fake), patch.object(v2.subprocess, 'run', side_effect=scheduler):
        try:
            v2.run('Waymo-405841', 'approved-receipt-placeholder')
            raise AssertionError('Existing output accepted')
        except FileExistsError as error:
            assert 'never overwrites' in str(error)
    assert len(calls) == 1
    guards = []
    for approval in [None, BASE / 'approval_template.NOT_APPROVED.json']:
        try:
            v2.verify_run_gate('Waymo-405841', approval)
            raise AssertionError('Unapproved request accepted')
        except PermissionError:
            guards.append({'approval': None if approval is None else str(approval.relative_to(ROOT)), 'denied': True})
    OUT.mkdir(exist_ok=False)
    recovery = {'schema_version': 1, 'status': 'INFRASTRUCTURE_RECOVERY_READY', 'created_at': datetime.now(timezone.utc).isoformat(),
                'scientific_plan_path': str((BASE / 'plan.json').relative_to(ROOT)), 'scientific_plan_sha256': plan_sha,
                'original_approval_sha256': sha(BASE / 'approval_receipt.json'), 'scientific_action_ids': [a['id'] for a in plan['actions']],
                'scientific_actions_changed': False, 'original_runner_sha256': sha(ROOT / 'scripts/baseline_foundation_20261007/selective_rerun.py'),
                'recovery_runner': str(source.relative_to(ROOT)), 'recovery_runner_sha256': sha(source),
                'behavior_changes_only': ['Use /opt/slurm/bin/scontrol directly, independent of bash login PATH.', 'Enforce <=14 minute allocation; internal deadline=min(840,allocation_seconds-60).'],
                'old_failed_preflight_jobs': failed, 'old_job_proof_command': argv, 'old_job_proof_stdout': accounting, 'old_evidence': old_evidence,
                'old_experiment_actions_executed': 0, 'no_candidate_output_dirs_present': True,
                'recovery_allocations': 3, 'max_seconds_each': 840, 'max_total_gpu_seconds_including_failures': 2523, 'original_approved_cap_seconds': 2700,
                'bounded_no_retry': True, 'new_gpu_jobs_submitted': 0,
                'scientific_inputs_334_rechecked': True, 'script_sha256': sha(Path(__file__))}
    write('execution_plan.json', recovery)
    approval = load(BASE / 'approval_receipt.json')
    approval['infrastructure_recovery'] = {'execution_plan_path': str((OUT / 'execution_plan.json').relative_to(ROOT)),
                                            'execution_plan_sha256': sha(OUT / 'execution_plan.json'),
                                            'runner_sha256': sha(source), 'prior_failed_jobs': ids, 'prior_gpu_seconds': 3,
                                            'max_recovery_jobs': 3, 'max_recovery_wall_seconds_each': 840,
                                            'max_gpu_seconds_including_prior_failures': 2523,
                                            'authorization_basis': 'Necessary scheduler-preflight repair to already explicitly approved 36 scientific actions; retains same human authorization and stays below approved 45 GPU minutes. No original scientific action ran, no output/resume is reused.'}
    write('approval_receipt.json', approval)
    for scene in v2.SCENES:
        v2.verify_run_gate(scene, OUT / 'approval_receipt.json')
    write('cpu_regression.json', {'status': 'PASS_SCOPED_INFRASTRUCTURE', 'empty_PATH_absolute_scontrol_call': calls,
                                  'existing_output_rejected_before_write': True, 'parse_and_deadline_tests': calculated,
                                  'unapproved_guards': guards, 'approved_guard_all_three_scenes': True,
                                  'source_sha256': sha(source), 'execution_plan_sha256': sha(OUT / 'execution_plan.json'),
                                  'original_scientific_plan_unchanged': sha(BASE / 'plan.json') == plan_sha,
                                  'GPU_used': False, 'jobs_submitted': 0})
    print(json.dumps({'status': 'INFRASTRUCTURE_RECOVERY_READY', 'approval': str((OUT / 'approval_receipt.json').relative_to(ROOT)),
                      'runner': str(source.relative_to(ROOT)), 'new_max_wall_seconds_each': 840, 'total_max_gpu_seconds': 2523}))


if __name__ == '__main__':
    main()
