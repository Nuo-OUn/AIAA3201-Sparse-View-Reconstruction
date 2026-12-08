"""Package and verify the local validation evidence; never remove source files."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
NAMESPACE = 'baseline_foundation_20261007'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    if not args.label.replace('_', '').isalnum():
        parser.error('Use a unique alphanumeric/underscore label')
    destination = ROOT / 'archive/baseline_validation_20261007'
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / (args.label + '.tar.gz')
    receipt = destination / (args.label + '.receipt.json')
    if archive.exists() or receipt.exists():
        raise FileExistsError('Retain each immutable evidence bundle')
    selected, excluded = [], []
    for base in (ROOT/'scripts'/NAMESPACE, ROOT/'runs'/NAMESPACE):
        for path in sorted(base.rglob('*')):
            relative = path.relative_to(ROOT).as_posix()
            if '.git' in path.parts or '__pycache__' in path.parts:
                continue
            if path.is_symlink():
                excluded.append({'path': relative, 'reason': 'symlink; original target retained'})
                continue
            if not path.is_file():
                continue
            if path.suffix.lower() in ('.pth', '.pt', '.npy', '.npz', '.safetensors', '.ply', '.zip', '.jgz', '.tar', '.gz'):
                excluded.append({'path': relative, 'reason': 'large binary model/tensor; original retained'})
                continue
            if path.stat().st_size > 5_000_000:
                excluded.append({'path': relative, 'reason': 'large artifact; hash reference and original retained'})
                continue
            selected.append((relative, path.read_bytes()))
    manifest = dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
                    scope='Portable local source and measured evidence snapshot, not a frozen baseline release',
                    files=[dict(path=name, bytes=len(data), sha256=digest(data)) for name, data in selected],
                    excluded=excluded,
                    remote_large_artifacts='hyan904@hpc2login.hpc.hkust-gz.edu.cn:/hpc2hdd/home/hyan904/project/Project_4/runs/'+NAMESPACE,
                    originals_removed=False)
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2)+'\n').encode('utf8')
    with archive.open('xb') as raw, tarfile.open(fileobj=raw, mode='w:gz') as tar:
        for name, data in selected + [('BUNDLE_MANIFEST.json', manifest_bytes)]:
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    expected = {row['path']: row['sha256'] for row in manifest['files']}
    expected['BUNDLE_MANIFEST.json'] = digest(manifest_bytes)
    with tarfile.open(archive, mode='r:gz') as tar:
        actual = {member.name: digest(tar.extractfile(member).read()) for member in tar.getmembers()}
    if actual != expected:
        raise ValueError('Archive read-back differs from captured input bytes; preserve for diagnosis')
    result = dict(status='PASS', archive=str(archive), bytes=archive.stat().st_size,
                  sha256=digest(archive.read_bytes()), file_count=len(expected),
                  excluded_count=len(excluded), originals_removed=False, baseline_frozen=False)
    with receipt.open('x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
