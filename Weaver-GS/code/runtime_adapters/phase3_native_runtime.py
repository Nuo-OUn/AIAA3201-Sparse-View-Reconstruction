"""Activate an isolated, SHA-bound sm90 build without replacing any environment."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys


def rewrite_device_guard(source, operator, count_error, inverse_error):
    """Switch the one device check and verify that reversing it reproduces the input AST."""
    tree = ast.parse(source)
    original = ast.dump(tree)
    guards = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and len(node.ops) == 1 and isinstance(node.ops[0], operator)
        and isinstance(node.left, ast.Constant) and node.left.value == 'A800'
        and 'get_device_name' in ast.unparse(node)
    ]
    if len(guards) != 1:
        raise ValueError(count_error)
    guards[0].left.value = 'H100'
    rewritten = ast.unparse(tree)

    # A second H100 comparison in the input would make the substitution ambiguous.
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant) and node.left.value == 'H100':
            node.left.value = 'A800'
    if ast.dump(tree) != original:
        raise ValueError(inverse_error)
    return rewritten


def activate_raster():
    root = Path('/workspace/accelerator/exp/ConsistencyGS/qss_phase3_20261111/runtime/raster_sm90')
    manifest_path = root / 'overlay_manifest.json'
    expected = os.environ.get('QSS_PHASE3_RASTER_MANIFEST_SHA256')
    if not expected or hashlib.sha256(manifest_path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Exact sm90 build manifest required')
    m = json.loads(manifest_path.read_text())
    if m['architecture'] != '9.0' or not m['source_unchanged'] or 'sm_90' not in m['elf_architectures']:
        raise RuntimeError('Unexpected native build')
    overlay = root / 'overlay'
    for rel, sha in m['files'].items():
        if hashlib.sha256((overlay / rel).read_bytes()).hexdigest() != sha:
            raise RuntimeError('Native extension changed: ' + rel)
    if any(n == 'diff_gaussian_rasterization' or n.startswith('diff_gaussian_rasterization.') for n in sys.modules):
        raise RuntimeError('Rasterizer already imported before architecture binding')
    sys.path.insert(0, str(overlay))
    os.environ['PYTHONPATH'] = str(overlay) + os.pathsep + os.environ.get('PYTHONPATH', '')
    print(json.dumps({'rasterizer_arch': 'sm90', 'manifest_sha256': expected,
                      'source_unchanged': True, 'overlay': str(overlay)}), flush=True)
    return m
