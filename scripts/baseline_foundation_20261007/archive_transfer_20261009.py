"""Retain an old transfer TAR on HDD with verified bytes and an atomic SSD link."""
import os
from pathlib import Path
import shutil
from geoquery_native_output_audit import save, sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/remaining_20261009/storage_v2'
SOURCE = ROOT / 'data/staging/co3d_full_transfer_local_cpu1.tar'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    expected_root = Path('/hpc2ssd/JH_DATA/spooler/hyan904/Project_4/data/staging').resolve()
    if SOURCE.is_symlink() or not SOURCE.is_file() or SOURCE.resolve().parent != expected_root:
        raise ValueError('Unexpected transfer source; preserve and inspect')
    # runs/ is also routed to SSD; archives/ is explicitly HDD-resident.
    dest = ROOT / 'archives/transfer_20261009' / SOURCE.name
    dest.parent.mkdir(parents=True, exist_ok=False)
    if not dest.resolve().is_relative_to(ROOT.resolve()) or dest.parent.stat().st_dev == SOURCE.stat().st_dev:
        raise ValueError('A distinct HDD destination within this project is required')
    size = SOURCE.stat().st_size
    original = sha(SOURCE)
    save(OUT / 'plan.json', {'source': str(SOURCE), 'resolved_source': str(SOURCE.resolve()),
        'destination': str(dest), 'bytes': size, 'sha256': original,
        'action': 'Copy to HDD, byte-hash verification, atomic replacement of original by symlink. No evidence deletion.'})
    with SOURCE.open('rb') as src, dest.open('xb') as out:
        shutil.copyfileobj(src, out, 8 << 20)
        out.flush(); os.fsync(out.fileno())
    if dest.stat().st_size != size or sha(dest) != original or sha(SOURCE) != original:
        raise ValueError('Retained copy or source changed; no replacement')
    link = SOURCE.with_name(SOURCE.name + '.verified_hdd_link')
    link.symlink_to(dest)
    os.replace(link, SOURCE)
    if SOURCE.resolve() != dest.resolve() or sha(SOURCE) != original:
        raise ValueError('Link verification failed; retained HDD archive remains available')
    save(OUT / 'receipt.json', {'status': 'RETAINED_COPY_SHA256_PASS', 'bytes_relocated_off_SSD': size,
        'sha256': original, 'source_path_preserved_as_symlink': str(SOURCE), 'retained_archive': str(dest),
        'experiment_results_removed': False, 'unrelated_files_touched': False})
    print('Retained transfer archive and original-path access verified;', size, 'bytes relocated off SSD')


if __name__ == '__main__': main()
