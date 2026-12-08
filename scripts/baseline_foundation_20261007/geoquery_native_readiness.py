"""Read-only inventory of the actual HPC native GeoQuery entry, no GPU/install."""
import hashlib
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
VENDOR = ROOT/'vendor/geoquery'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'actual_hpc_inventory.json').exists():
        raise FileExistsError('Preserve existing inventory')
    commit = subprocess.check_output(['git', '-C', str(VENDOR), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != '8439c4ffdf87783c9dbc29329c72df77ab13e01d':
        raise ValueError('Pinned GeoQuery changed')
    source_names = ['README.md', 'requirements.txt', 'src/model.py',
                    'examples_geoquery/utils.py', 'examples_geoquery/gsplat/requirements.txt',
                    'examples_geoquery/gsplat/train_geoquery_gsplat.py',
                    'examples_geoquery/gsplat/datasets/colmap_sparse_depth.py']
    sources = {}
    for name in source_names:
        p = VENDOR/name
        sources['vendor/geoquery/'+name] = sha(p)
        target = OUT/'pinned_sources'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(p.read_bytes())
        elif sha(target) != sha(p):
            raise ValueError('Existing copied source differs')
    source_names = ['nerfview', 'tyro', 'viser', 'torchmetrics', 'fused_ssim', 'tensorboard',
                    'omegaconf', 'gsplat', 'splines', 'pycolmap', 'tensorly', 'imageio']
    modules = {}
    for name in source_names:
        spec = importlib.util.find_spec(name)
        modules[name] = None if spec is None else spec.origin
    distributions = [{'name':d.metadata['Name'], 'version':d.version, 'path':str(d._path)} for d in md.distributions()]
    paths = ['envs/overlays/geoquery_gsplat153', 'weights/geoquery',
             'data/raw/official_validation/room', 'data/raw/official_validation/mipnerf360/room']
    row = {'commit':commit, 'vendor_diff':subprocess.check_output(['git','-C',str(VENDOR),'diff','--name-only','HEAD'],text=True),
           'source_sha256':sources,'python':sys.version,'executable':sys.executable,
           'base_module_paths':modules,'installed_distributions':distributions,
           'existing_paths':{p:(ROOT/p).exists() for p in paths},
           'missing_optional_native_example_dependencies': [n for n,v in modules.items() if v is None],
           'gpu_seconds':0, 'installed_or_upgraded':False,
           'scope':'No native training was executed; renderer-only gsplat overlay is separate from the base environment.'}
    with (OUT/'actual_hpc_inventory.json').open('x',encoding='utf8') as f:
        json.dump(row,f,indent=2)
    print(json.dumps({'commit':commit,'missing_native_modules':row['missing_optional_native_example_dependencies']}))


if __name__ == '__main__':
    main()
