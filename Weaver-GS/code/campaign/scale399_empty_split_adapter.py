"""Omit undefined aggregate rows for empty splits; keep every camera metric."""
import ast
import copy
import inspect
import json
from scale399_qss import checked


def source_with_empty_split_guard(source):
    tree = ast.parse(source)
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)
             and ast.unparse(n.target) == '(split, cameras)'
             and ast.unparse(n.iter) == "plan['splits'].items()"]
    if len(loops) != 1:
        raise ValueError('Expected exact native split loop')
    original = copy.deepcopy(tree)
    guard = ast.parse('if not cameras:\n continue').body[0]
    loops[0].body.insert(0, guard)
    inverse = copy.deepcopy(tree)
    loop = next(n for n in ast.walk(inverse) if isinstance(n, ast.For)
                and ast.unparse(n.target) == '(split, cameras)')
    loop.body.pop(0)
    if ast.dump(inverse) != ast.dump(original):
        raise ValueError('Evaluation changed beyond empty-split aggregate omission')
    return ast.unparse(ast.fix_missing_locations(tree))


def install(native):
    transform = native.transform_worker
    def transform_worker(source, counts, **kwargs):
        if kwargs.get('reference'):
            return transform(source, counts, **kwargs)
        tree = ast.parse(transform(source, counts, **kwargs))
        run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        positions = [i for i,n in enumerate(run.body) if isinstance(n,ast.If)
                     and 'native_update_gate.json' in ast.unparse(n.test)]
        if len(positions) != 1:
            raise ValueError('Expected exact native update-gate boundary')
        guard = ast.parse("if runtime.state['iteration'] == 7000 and not (output/'evaluation/7000/complete.json').exists():\n evaluate(manager,plan,output,7000,runtime.latest)").body[0]
        run.body.insert(positions[0],guard)
        return ast.unparse(ast.fix_missing_locations(tree))
    native.transform_worker = transform_worker
    original = native.bind
    def bind(spec, **kwargs):
        modules, out, counts = original(spec, **kwargs)
        if spec['method'] == 'Reference_ThreeMode':
            return modules, out, counts
        evaluation = modules['evaluation']
        checked(spec['source_files']['native_evaluation'])
        source = inspect.getsource(evaluation.evaluate)
        exec(compile(source_with_empty_split_guard(source), evaluation.__file__, 'exec'), evaluation.__dict__)
        # worker imported evaluate directly before this adapter was bound.
        modules['worker'].evaluate = evaluation.evaluate
        print(json.dumps(dict(stage='EMPTY_SPLIT_AGGREGATE_FIX', source=spec['source_files']['native_evaluation'],
                              per_camera_metrics_unchanged=True, camera_membership_unchanged=True)), flush=True)
        return modules, out, counts
    native.bind = bind
