"""Build/check the non-Omega experiment graph; submission requires --submit.

Preparation is safe to run locally. Execution is limited to the primary HPC
workspace, reuses the shared budget ledger, and refuses a second controller.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256

PRIMARY = Path('/hpc2hdd/home/hyan904/project/Project_4')
CONFIG = 'configs/prepared_suite.json'
PLAN = 'configs/prepared_pipeline.json'


def inside(root, relative):
    candidate = Path(relative)
    if candidate.is_absolute() or '..' in candidate.parts:
        raise ValueError(f'Project-relative path required: {relative}')
    # HPC data/weights are intentionally symlinks into this user's SSD space.
    return root / candidate


def graph_validate(stages):
    names = [stage['name'] for stage in stages]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate stage names')
    known = set(names)
    by_name = {stage['name']: stage for stage in stages}
    for stage in stages:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}', stage['name']):
            raise ValueError(f'Invalid Slurm stage name: {stage["name"]}')
        if 'vggt_omega' in json.dumps(stage).lower() or 'vggt-omega' in json.dumps(stage).lower():
            raise ValueError('Omega stage found in non-Omega preparation')
        if not stage.get('outputs') or not stage.get('command'):
            raise ValueError(f'Missing command/outputs: {stage["name"]}')
        if not set(stage.get('depends', [])) <= known:
            raise ValueError(f'Unknown dependency: {stage["name"]}')
        for spec in stage['outputs'] + stage.get('requires', []):
            inside(Path('.'), spec['path'])
        if stage.get('formal') and stage.get('prefer_debug'):
            raise ValueError(f'Formal benchmarks may not run in free debug: {stage["name"]}')
    visiting, visited = set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError('Cycle in experiment graph')
        if name in visited:
            return
        visiting.add(name)
        for dependency in by_name[name].get('depends', []):
            visit(dependency)
        visiting.remove(name)
        visited.add(name)

    for name in names:
        visit(name)


def build(parts, root=ROOT, extensions=False, full_grid=False):
    if full_grid and 'part3' not in parts:
        raise ValueError('--full-grid requires Part 3 in the selected parts')
    stages, config_paths = [], [CONFIG, 'configs/part1.json']
    if 'part1' in parts:
        source = load_json(root / 'configs/pipeline.json')
        for stage in source['stages']:
            if stage['name'] == 'omega_assets' or 'vggt_omega' in json.dumps(stage):
                continue
            stages.append({**stage, 'part': 'part1'})
        config_paths.append('configs/pipeline.json')
        if extensions:
            extra = importlib.import_module('p4.part1_extensions')
            extra_config = load_json(root / 'configs/part1_extensions.json')
            stages.extend({**stage, 'part': 'part1'} for stage in extra.build_stages(extra_config))
            config_paths.append('configs/part1_extensions.json')
            config_paths.extend(path.relative_to(root).as_posix()
                                for path in (root / 'configs/part1_extensions').glob('*.json'))
    for part in ('part2', 'part3'):
        if part not in parts:
            continue
        module = importlib.import_module('p4.' + part)
        config = load_json(root / f'configs/{part}.json')
        if part == 'part3':
            smoke = load_json(root / 'configs/part3_smoke.json')
            stages.extend({**stage, 'part': part} for stage in module.build_stages(
                smoke, config_path='configs/part3_smoke.json'))
            config_paths.append('configs/part3_smoke.json')
        selected_scenes = None
        if extensions:
            selected_scenes = list(config['scenes']) + list(config.get('extra_scenes', []))
            config_paths.append('configs/extra_data.json')
        options = {'full_grid': full_grid} if part == 'part3' else {}
        stages.extend({**stage, 'part': part} for stage in module.build_stages(config, scenes=selected_scenes, **options))
        config_paths.append(f'configs/{part}.json')
    # Native Part 1 publishes these snapshots during training. They are
    # intermediate products, not external inputs or additional completion gates.
    for stage in stages:
        if stage.get('part') == 'part1' and '--checkpoint-iterations' in stage['command']:
            command = stage['command']
            output = command[command.index('--output') + 1]
            index = command.index('--checkpoint-iterations') + 1
            snapshots = []
            for item in command[index:]:
                if item.startswith('--'):
                    break
                snapshots.append(int(item))
            stage['provides'] = [{'path': f'{output}/point_cloud/iteration_{iteration}/{filename}'}
                                 for iteration in snapshots for filename in ('point_cloud.ply', 'metadata.json')]
    graph_validate(stages)
    source_paths = list(dict.fromkeys(config_paths))
    if (root / 'configs/later_assets.lock.json').is_file() and set(parts) & {'part2', 'part3'}:
        source_paths.append('configs/later_assets.lock.json')
    for directory in ('p4', 'scripts'):
        source_paths.extend(path.relative_to(root).as_posix() for path in (root / directory).rglob('*')
                            if path.is_file() and path.suffix in ('.py', '.sh') and '__pycache__' not in path.parts)
    plan = {'schema_version': 1, 'parts': parts, 'extensions': extensions, 'full_grid': full_grid,
            'excluded_initializers': ['vggt_omega'],
            'source_sha256': {name: sha256(root / name) for name in sorted(set(source_paths))},
            'stages': stages}
    atomic_json(root / PLAN, plan)
    return plan


def verify_plan(plan, root=ROOT):
    graph_validate(plan['stages'])
    for name, expected in plan['source_sha256'].items():
        path = inside(root, name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Source/config changed since preparation; rebuild the plan: {name}')


def artifact_ready(spec, root=ROOT):
    path = inside(root, spec['path'])
    if not path.is_file():
        return False
    if 'field' in spec:
        try:
            return load_json(path).get(spec['field']) == spec['value']
        except (ValueError, OSError, TypeError, AttributeError):
            return False
    return True


def readiness(plan, root=ROOT):
    verify_plan(plan, root)
    stages = plan['stages']
    producers = {spec['path']: stage['name'] for stage in stages
                 for spec in stage['outputs'] + stage.get('provides', [])}
    states, missing = {}, {}
    by_name = {s['name']: s for s in stages}
    for stage in stages:
        if all(artifact_ready(spec, root) for spec in stage['outputs']):
            states[stage['name']] = 'OUTPUTS_PRESENT'
            continue
        external = [spec['path'] for spec in stage.get('requires', [])
                    if not artifact_ready(spec, root) and spec['path'] not in producers]
        deferred = [spec['path'] for spec in stage.get('requires', [])
                    if not artifact_ready(spec, root) and spec['path'] in producers]
        dependencies = [dep for dep in stage.get('depends', [])
                        if not all(artifact_ready(spec, root) for spec in by_name[dep]['outputs'])]
        if external:
            states[stage['name']] = 'BLOCKED_EXTERNAL_INPUTS'
            missing[stage['name']] = external
        elif deferred or dependencies:
            states[stage['name']] = 'WAITING_FOR_PREDECESSOR'
        else:
            states[stage['name']] = 'READY_TO_SUBMIT'
    controls = load_json(root / CONFIG)
    extension_gate = (bool(set(plan['parts']) & {'part2', 'part3'}) or plan.get('extensions', False)) and not controls['paid_extensions_authorized']
    return {'checked_at': datetime.now(timezone.utc).isoformat(), 'parts': plan['parts'],
            'code_graph_validated': True, 'stage_count': len(stages),
            'state_counts': dict(Counter(states.values())), 'stages': states,
            'missing_external_inputs': missing,
            'paid_extensions_authorized': not extension_gate,
            'scope': 'Preparation only; OUTPUTS_PRESENT does not certify benchmark validity or GPU startup.'}


def other_controllers(jobs, own_id=None):
    return [job for job in jobs if str(job['job_id']) != str(own_id)
            and job['job_name'].startswith(('p4_controller', 'p4_prepared_controller'))]


def execution_guard(plan, root=ROOT, jobs=None):
    if root.resolve() != PRIMARY.resolve() or os.name != 'posix':
        raise ValueError('Submit only from the primary HPC workspace')
    verify_plan(plan, root)
    controls = load_json(root / CONFIG)
    if (set(plan['parts']) & {'part2', 'part3'} or plan.get('extensions', False)) and not controls['paid_extensions_authorized']:
        raise ValueError('Part 2/3 compute budget not authorized; preparation is complete independently of this gate')
    from scripts.submit_job import current_jobs
    jobs = current_jobs() if jobs is None else jobs
    conflicts = other_controllers(jobs, os.environ.get('SLURM_JOB_ID'))
    if conflicts:
        raise ValueError('Another Project 4 controller is active; keep using it and do not create duplicate work')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts', nargs='+', choices=['part1', 'part2', 'part3'],
                        default=['part1', 'part2', 'part3'])
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--extensions', action='store_true', help='Include prepared extra scenes and Part 1 seed repeats')
    parser.add_argument('--full-grid', action='store_true', help='Opt into all Part 3 scene/seed/ablation combinations')
    parser.add_argument('--submit', action='store_true', help='Explicitly launch the prepared CPU controller')
    parser.add_argument('--write-report', action='store_true')
    args = parser.parse_args()
    try:
        parts = sorted(set(args.parts))
        plan = build(parts, extensions=args.extensions, full_grid=args.full_grid) if args.build else load_json(ROOT / PLAN)
        if parts != sorted(plan['parts']):
            raise ValueError('Selected parts differ from the saved graph; pass --build')
        if bool(plan.get('extensions')) != args.extensions:
            raise ValueError('Extension selection differs from saved graph; pass --build')
        if bool(plan.get('full_grid')) != args.full_grid:
            raise ValueError('Full-grid selection differs from saved graph; pass --build')
        result = readiness(plan)
        if args.write_report:
            atomic_json(ROOT / 'logs/prepared_suite_readiness.json', result)
        if args.submit:
            execution_guard(plan)
            if result['missing_external_inputs']:
                raise ValueError('Required external inputs are missing; inspect --write-report before submission')
            hours = load_json(ROOT / CONFIG)['controller_max_hours']
            minutes = int(hours * 60)
            command = [sys.executable, str(ROOT / 'scripts/submit_job.py'), '--stage',
                       'prepared_controller', '--cpu-only', '--paid', '--cpus', '1', '--mem', '2G',
                       '--time', f'{minutes // 60:02d}:{minutes % 60:02d}:00', '--',
                       'bash', 'scripts/run_python.sh', 'scripts/prepared_controller.py', '--execute']
            submitted = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
            result['controller_submission'] = json.loads(submitted.stdout)
            if submitted.returncode:
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return submitted.returncode
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, ImportError) as exc:
        print(json.dumps({'status': 'NOT_READY', 'reason': str(exc)}, ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
