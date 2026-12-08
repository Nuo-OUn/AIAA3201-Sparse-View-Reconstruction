"""Import only verified small evidence; refuse any conflicting local changes."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
REL = Path('runs/baseline_foundation_20261007/followthrough_20261009')
EXPECTED = 'ce0789e264b8ed48014322cc8d4ac815d1ee84d68ab086c218484554ae221a2f'


def main():
    archive = ROOT / 'data/staging/followthrough_short_v1.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError('Bundle hash mismatch')
    with tarfile.open(archive,'r:gz') as tar:
        blobs = {}
        for member in tar.getmembers():
            path = Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts or not path.is_relative_to(REL) or member.name in blobs:
                raise ValueError('Unsafe or duplicate archive entry')
            blobs[path.as_posix()] = tar.extractfile(member).read()
    manifest_path = (REL / 'closeout_v1/collection_manifest.json').as_posix()
    manifest = json.loads(blobs[manifest_path])
    if set(blobs) != {r['path'] for r in manifest['files']} | {manifest_path}:
        raise ValueError('Unmanifested archive content')
    for row in manifest['files']:
        data = blobs[row['path']]
        if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('Evidence hash mismatch: ' + row['path'])
    for name,data in blobs.items():
        target = ROOT / name
        if target.is_symlink() or not target.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError('Unexpected local path')
        if target.exists() and target.read_bytes() != data:
            raise ValueError('Preserve conflicting local content: ' + name)
    for name,data in blobs.items():
        target = ROOT / name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): target.write_bytes(data)
    receipt = {'status':'PASS','files_verified':len(manifest['files']),
        'archive_sha256':EXPECTED,'unknown_local_changes_overwritten':False,'models_or_weights_copied':False}
    with (ROOT / REL / 'closeout_v1/local_collection_verification.json').open('x',encoding='utf8') as f:
        json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))


if __name__ == '__main__': main()
