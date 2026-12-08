"""Keep a verified HDD copy of one old transfer archive and preserve its path."""
import os
from pathlib import Path
import shutil
from geoquery_native_output_audit import save, sha

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/staging/co3d_full_transfer_local_cpu_parallel1.tar'
OUT = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009/storage'


def main():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation required')
    expected = Path('/hpc2ssd/JH_DATA/spooler/hyan904/Project_4/data/staging').resolve()
    dest = ROOT / 'archives/transfer_20261009' / SOURCE.name
    if SOURCE.is_symlink() or not SOURCE.is_file() or SOURCE.resolve().parent != expected:
        raise ValueError('Unexpected source; preserve and inspect')
    if not dest.resolve().is_relative_to(ROOT.resolve()) or dest.exists() or dest.parent.stat().st_dev == SOURCE.stat().st_dev:
        raise ValueError('New HDD archive within project required')
    OUT.mkdir(parents=True, exist_ok=False)
    size, digest = SOURCE.stat().st_size, sha(SOURCE)
    save(OUT / 'plan.json', {'source':str(SOURCE),'resolved_source':str(SOURCE.resolve()),
        'destination':str(dest),'bytes':size,'sha256':digest,'job_id':os.environ['SLURM_JOB_ID'],
        'action':'Retain byte-verified HDD copy and original-path symlink; no experiment data discarded.'})
    with SOURCE.open('rb') as src, dest.open('xb') as out:
        shutil.copyfileobj(src, out, 8 << 20)
        out.flush(); os.fsync(out.fileno())
    if dest.stat().st_size != size or sha(dest) != digest or sha(SOURCE) != digest:
        raise ValueError('Copy/source check failed; source unchanged')
    link = SOURCE.with_name(SOURCE.name + '.verified_hdd_link')
    link.symlink_to(dest)
    os.replace(link, SOURCE)
    if SOURCE.resolve() != dest.resolve() or sha(SOURCE) != digest:
        raise ValueError('Link check failed; verified HDD copy retained')
    save(OUT / 'receipt.json', {'status':'RETAINED_COPY_SHA256_PASS','bytes_relocated_off_SSD':size,
        'sha256':digest,'retained_archive':str(dest),'source_path_preserved_as_symlink':str(SOURCE),
        'experiment_results_removed':False,'unrelated_files_touched':False})
    print('Verified archive retained on HDD:', size, 'bytes')


if __name__ == '__main__': main()
