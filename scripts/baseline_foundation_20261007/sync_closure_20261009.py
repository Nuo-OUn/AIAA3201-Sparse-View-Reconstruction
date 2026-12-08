"""Deliver the scoped closeout without discarding earlier HPC documents."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
CLOSURE = BASE / 'closure_20261009'
MANIFEST = CLOSURE / 'delivery_manifest.json'
ARCHIVE = ROOT / 'data/staging/baseline_closure_20261009_docs.tar'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def build():
    docs = [BASE / 'REPORT.zh-CN.md', BASE / 'PLAN.zh-CN.md',
            BASE / 'acceptance_table.json', ROOT / 'docs/BASELINE_FOUNDATION.zh-CN.md']
    files = docs + [CLOSURE / name for name in (
        'REPORT.zh-CN.md', 'acceptance_table.json', 'publication_receipt.json',
        'vggt_full_acceptance_local.json')]
    files += [ROOT / 'scripts/baseline_foundation_20261007' / name for name in (
        'update_closure_20261009.py', 'sync_closure_20261009.py')]
    rows = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        rows.append({'path': rel, 'sha256': sha(path), 'bytes': path.stat().st_size,
                     'previous_sha256': sha(CLOSURE / 'before_documents' / rel)
                     if path in docs else None})
    with tarfile.open(ARCHIVE, 'x') as archive:
        for row in rows:
            archive.add(ROOT / row['path'], arcname=row['path'], recursive=False)
    save(MANIFEST, {'files': rows, 'archive_sha256': sha(ARCHIVE)})
    print(json.dumps({'files': len(rows), 'bytes': ARCHIVE.stat().st_size}))


def apply():
    plan = json.loads(MANIFEST.read_text(encoding='utf8'))
    assert sha(ARCHIVE) == plan['archive_sha256']
    rows = {row['path']: row for row in plan['files']}
    payload = {}
    with tarfile.open(ARCHIVE, 'r') as archive:
        members = archive.getmembers()
        assert len(members) == len(rows) and {m.name for m in members} == set(rows)
        for member in members:
            rel = PurePosixPath(member.name)
            assert member.isfile() and not rel.is_absolute() and '..' not in rel.parts
            data = archive.extractfile(member).read()
            row, path = rows[member.name], ROOT / member.name
            assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
            if path.exists():
                assert sha(path) in {row['sha256'], row['previous_sha256']}, member.name
            payload[member.name] = data
    backups = []
    for rel, data in payload.items():
        path = ROOT / rel
        if path.exists() and sha(path) == rows[rel]['sha256']:
            continue
        if path.exists():
            backup = CLOSURE / 'hpc_before_documents' / rel
            backup.parent.mkdir(parents=True, exist_ok=True)
            with backup.open('xb') as stream:
                stream.write(path.read_bytes())
            backups.append(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + '.closure_20261009_new')
        with temp.open('xb') as stream:
            stream.write(data)
        temp.replace(path)
    assert all(sha(ROOT / row['path']) == row['sha256'] for row in rows.values())
    receipt = {'status': 'PASS', 'files': len(rows), 'archived_previous_documents': backups,
               'manifest_sha256': sha(MANIFEST)}
    save(CLOSURE / 'delivery_verification.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['build', 'apply'])
    {'build': build, 'apply': apply}[parser.parse_args().mode]()
