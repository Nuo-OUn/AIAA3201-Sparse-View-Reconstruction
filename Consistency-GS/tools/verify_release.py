"""Check the release payload and recompute the published tables on CPU."""
import ast
import hashlib
import json
import math
import re

from summarize import METRICS, ROOT, load, tables


ALLOWED = {'.py', '.json', '.md', '.csv', '.txt', '.png', '.patch'}
PRIVATE_TEXT = (
    r'(?:gh[pousr]_[A-Za-z0-9]{25,}|hf_[A-Za-z0-9]{25,})',
    r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
    r'(?:/hpc[23](?:hdd|ssd)/(?:home|JH_DATA)/|[CE]:[/\\]Users[/\\])',
)


def read_json(relative_path):
    return json.loads((ROOT / relative_path).read_bytes())


def check_file(row):
    path = ROOT / row['path']
    data = path.read_bytes()
    assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256'], path
    assert len(data) < 10_000_000, ('Unexpected large file', path)
    assert path.suffix in ALLOWED or path.name == '.gitignore', path
    if path.suffix == '.png':
        return
    if path.suffix == '.py':
        ast.parse(data.decode('utf-8'), filename=str(path))
    if path.suffix == '.json':
        json.loads(data)
    text = data.decode('utf-8-sig')
    assert not any(re.search(pattern, text) for pattern in PRIVATE_TEXT), path


def check_links():
    count = 0
    for path in ROOT.rglob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            if target.startswith(('https:', 'http:', '#')):
                continue
            assert (path.parent / target.split('#')[0]).exists(), (path, target)
            count += 1
    return count


def check_tables():
    count = 0
    for name, computed in tables().items():
        saved = load(ROOT / 'results/main' / f'{name}.csv')
        assert len(saved) == len(computed), name
        for expected, actual in zip(computed, saved):
            assert actual.keys() == expected.keys(), name
            for key in expected.keys() - set(METRICS):
                assert actual[key] == expected[key], (name, key)
            for metric in METRICS:
                value = float(expected[metric])
                assert math.isfinite(value) and abs(value - float(actual[metric])) < 1e-12, (name, metric)
                count += 1
    return count


def check_scope():
    assert len(load(ROOT / 'results/scale12/generation_per_camera.csv')) == 5640
    assert len(load(ROOT / 'results/g1_repair/repair_per_camera.csv')) == 2256
    assert len(load(ROOT / 'results/scale12_30k/per_frame.csv')) == 11760
    assert not (ROOT / 'code/scripts/consistency_gs_g1_followup_20261026/reconstruction').exists()
    assert not any('G1' in row['model'] for row in load(ROOT / 'results/scale12_30k/results.csv'))
    assert read_json('configs/g1_repair/effective_scope.json')['reconstruction'] == 'CANCELLED_NOT_RUN'


def main():
    manifest = read_json('provenance/release_manifest.json')
    for row in manifest:
        check_file(row)
    sources = read_json('provenance/source_manifest.json')
    for row in sources:
        path = ROOT / row['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['published_sha256'], path

    checks = len(manifest) + len(sources) + check_links() + check_tables()
    check_scope()
    print(json.dumps({
        'status': 'PASS', 'checks': checks, 'files': len(manifest),
        'scope': 'CPU archive integrity and saved-metric reaggregation only; no GPU reproduction',
    }, indent=2))


if __name__ == '__main__':
    main()
