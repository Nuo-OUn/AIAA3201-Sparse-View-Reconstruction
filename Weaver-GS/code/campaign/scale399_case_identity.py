"""Resolve native reference cases without dropping the dataset namespace."""
import ast
import copy
import inspect
import json
from pathlib import PurePosixPath


def select_case(cases, root, run, expected):
    root, run = PurePosixPath(root), PurePosixPath(run)
    task = PurePosixPath(expected)
    if task.is_absolute() or '..' in task.parts or '..' in root.parts or '..' in run.parts:
        raise ValueError('Invalid native case identity')
    relative = root.relative_to(run / 'cases').as_posix()
    if relative != expected:
        raise ValueError('Native case path differs from immutable specification')
    matches = [c for c in cases if c['task'] == relative]
    if len(matches) != 1:
        raise ValueError('Expected one exact namespaced native case')
    return matches[0]


def patched_source(source):
    tree = ast.parse(source)
    original = copy.deepcopy(tree)
    old = ast.parse("next(c for c in case if c['task']==runtime.root.name)", mode='eval').body
    new = ast.parse('_scale399_select_case(case, runtime.root, C.RUN, _scale399_expected_case)', mode='eval').body
    class Replace(ast.NodeTransformer):
        def __init__(self, before, after):
            self.before, self.after, self.count = before, after, 0
        def visit_Call(self, node):
            if ast.dump(node) == ast.dump(self.before):
                self.count += 1
                return ast.copy_location(copy.deepcopy(self.after), node)
            return self.generic_visit(node)
    edit = Replace(old, new)
    tree = edit.visit(tree)
    inverse = Replace(new, old).visit(copy.deepcopy(tree))
    if edit.count != 1 or ast.dump(inverse) != ast.dump(original):
        raise ValueError('Reference edit must change only the exact case lookup')
    return ast.unparse(ast.fix_missing_locations(tree))


def install(native):
    original = native.load_three_mode
    def load_three_mode(spec, destination):
        modules = original(spec, destination)
        generation = modules['generation']
        source = inspect.getsource(generation.generate)
        generation._scale399_select_case = select_case
        generation._scale399_expected_case = spec['scene'] + '__' + spec['group']
        exec(compile(patched_source(source), generation.__file__, 'exec'), generation.__dict__)
        print(json.dumps(dict(stage='NAMESPACED_CASE_IDENTITY', task=generation._scale399_expected_case,
                              generation_math_rng_camera_unchanged=True)), flush=True)
        return modules
    native.load_three_mode = load_three_mode
