"""Guarded final-document delivery with independent local/HPC source matching."""
import argparse
import json
import tarfile

import sync_closure_20261009 as delivery

ROOT = delivery.ROOT
BASE = ROOT / 'runs/baseline_foundation_20261007'
C = BASE / 'closure_20261009'
OUT = C / 'geoquery_complete_v1'
delivery.CLOSURE = OUT
delivery.MANIFEST = OUT / 'delivery_manifest.json'
delivery.ARCHIVE = ROOT / 'data/staging/geoquery_complete_documents_20261009.tar'


def build():
    receipt = json.loads((OUT / 'publication_receipt.json').read_text(encoding='utf8'))
    files = [ROOT / path for path in receipt['files_sha256']]
    files += [OUT / 'publication_receipt.json', OUT / 'local_collection_verification.json']
    files += [ROOT / 'scripts/baseline_foundation_20261007' / name for name in (
        'publish_geoquery_closeout_20261009.py', 'sync_geoquery_complete_20261009.py')]
    rows = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        before = OUT / 'before_documents' / rel
        rows.append({'path': rel, 'sha256': delivery.sha(path), 'bytes': path.stat().st_size,
                     'previous_sha256': delivery.sha(before) if before.exists() else None})
    with tarfile.open(delivery.ARCHIVE, 'x') as archive:
        for row in rows:
            archive.add(ROOT / row['path'], arcname=row['path'], recursive=False)
    delivery.save(delivery.MANIFEST, {'files': rows, 'archive_sha256': delivery.sha(delivery.ARCHIVE)})
    print(json.dumps({'files': len(rows), 'bytes': delivery.ARCHIVE.stat().st_size}))


def apply():
    manifest = json.loads(delivery.MANIFEST.read_text(encoding='utf8'))
    assert delivery.sha(delivery.ARCHIVE) == manifest['archive_sha256']
    snapshot_rel = (OUT / 'foundation_source_snapshot.json').relative_to(ROOT).as_posix()
    with tarfile.open(delivery.ARCHIVE, 'r') as archive:
        snapshot = json.loads(archive.extractfile(snapshot_rel).read())
    differences = [row['path'] for row in snapshot['files']
                   if not (ROOT / row['path']).is_file() or delivery.sha(ROOT / row['path']) != row['sha256']]
    if differences:
        raise ValueError('Source mirror differs; do not publish an identical-source claim: ' + str(differences))
    assert delivery.sha(ROOT / 'runs/baseline_v1_evaluation_20261008/index.json') == snapshot['project_results_index_sha256']
    delivery.apply()
    delivery.save(OUT / 'source_mirror_verification.json', {'status': 'PASS', 'matched_source_and_config_files': len(snapshot['files']),
                  'project_results_index_unchanged': True, 'snapshot_sha256': delivery.sha(OUT / 'foundation_source_snapshot.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['build', 'apply'])
    {'build': build, 'apply': apply}[parser.parse_args().mode]()
