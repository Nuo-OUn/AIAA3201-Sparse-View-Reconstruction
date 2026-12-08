"""Verify and import the small evidence bundle; reject unknown local changes."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
REL = Path('runs/baseline_foundation_20261007/remaining_20261009')


def main():
    archive = ROOT / 'data/staging/remaining_validation_20261009.tar.gz'
    expected = 'af36c4a88e89add5f3eb17d616d4121561757855df83c2a79db2493e50785190'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected
    with tarfile.open(archive, 'r:gz') as tar:
        blobs = {}
        for member in tar.getmembers():
            path = Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe archive member')
            blobs[path.as_posix()] = tar.extractfile(member).read()
    manifest = json.loads(blobs[(REL / 'collection_manifest.json').as_posix()])
    for row in manifest['files']:
        data = blobs[row['path']]
        assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
    for name, data in blobs.items():
        target = ROOT / name
        if target.exists() and target.read_bytes() != data:
            backup_name = (REL / 'before_documents' / name).as_posix()
            if backup_name not in blobs or target.read_bytes() != blobs[backup_name]:
                raise ValueError('Unrecognized local changes; do not overwrite: ' + name)
    for name, data in blobs.items():
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
    receipt = {'status': 'PASS', 'files_verified': len(manifest['files']), 'archive_sha256': expected,
               'unknown_local_changes_overwritten': False}
    with (ROOT / REL / 'local_collection_verification.json').open('x', encoding='utf8') as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt))


if __name__ == '__main__': main()
