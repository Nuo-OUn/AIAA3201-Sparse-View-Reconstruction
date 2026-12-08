"""Offline native-example preparation in a new overlay; never train a model.

Run in an allocated CPU job under the existing geoquery Python. The old Python
environment, renderer overlay and official repository remain read-only.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
from geoquery_gsplat_setup import environment

EVIDENCE=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
OUT=EVIDENCE/'installation_v1'
TARGET=ROOT/'envs/overlays/geoquery_native_8439c4f_v1'
RENDERER=ROOT/'envs/overlays/geoquery_gsplat153'
VENDOR=ROOT/'vendor/geoquery'


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2)


def extract_source(archive_path,destination,repository,commit):
    prefix=repository.split('/')[1]+'-'+commit
    destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive_path) as archive:
        if sum(r.file_size for r in archive.infolist())>50_000_000:
            raise ValueError('Unexpected source expansion')
        for info in archive.infolist():
            parts=PurePosixPath(info.filename).parts
            if not parts or parts[0]!=prefix or '..' in parts or stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('Source archive path or link rejected')
            target=destination.joinpath(*parts[1:])
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Source destination escape')
            if info.is_dir():target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as f:f.write(archive.read(info))


def run(name,command,*,cwd=ROOT,timeout=600):
    started=time.monotonic()
    log=OUT/(name+'.log')
    with log.open('x') as f:
        result=subprocess.run(command,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    row={'command':command,'cwd':str(cwd),'seconds':time.monotonic()-started,'returncode':result.returncode,'log_sha256':sha(log)}
    save(OUT/(name+'.command.json'),row)
    if result.returncode:raise RuntimeError('Native preparation failed: '+name)
    return row


def main():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS') or os.environ.get('SLURM_STEP_GPUS'):
        raise RuntimeError('Allocated CPU resources only')
    if Path(sys.prefix).name!='geoquery':raise RuntimeError('Use the existing pinned GeoQuery interpreter')
    recovered=EVIDENCE/'transport_recovery_v1/hpc_import.json'
    receipt=read(recovered if recovered.exists() else EVIDENCE/'native_assets_download_receipt.json')
    if receipt['status']!='ASSETS_DOWNLOADED_NOT_INSTALLED_OR_TRAINED':
        raise ValueError('Complete validated assets required before installation')
    if OUT.exists() or TARGET.exists():raise FileExistsError('Preserve any previous/partial setup')
    OUT.mkdir()
    before=environment()
    prior=read(EVIDENCE/'actual_hpc_inventory.json')
    actual={d['name'].lower().replace('_','-'):d['version'] for d in before['package_metadata_inventory']}
    expected={d['name'].lower().replace('_','-'):d['version'] for d in prior['installed_distributions']}
    if actual!=expected:raise ValueError('Base package versions changed from dependency resolution')
    if before['torch']!='2.6.0+cu124' or before['torch_cuda']!='12.4':raise ValueError('Pinned Torch/CUDA changed')
    save(OUT/'environment_before.json',before)
    native_commit=subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()
    if native_commit!=prior['commit']:raise ValueError('Official native commit changed')
    subprocess.run(['git','-C',str(VENDOR),'diff','--exit-code'],check=True,capture_output=True)
    for file,expected_hash in prior['source_sha256'].items():
        if sha(ROOT/file)!=expected_hash:raise ValueError('Official source changed: '+file)
    for file in receipt['files']:
        if sha(ROOT/file['path'])!=file['sha256']:raise ValueError('Downloaded asset changed: '+file['path'])
    old_renderer=read(ROOT/'runs/baseline_foundation_20261007/geoquery_gsplat/install_receipt.json')['overlay_file_sha256']
    for file,expected_hash in old_renderer.items():
        if sha(RENDERER/file)!=expected_hash:raise ValueError('Original renderer overlay changed')
    spec=read(EVIDENCE/'native_assets_download_plan.json')
    cache=ROOT/spec['new_package_cache']
    pip=[sys.executable,'-m','pip','install','--no-deps','--no-index','--no-build-isolation','--no-compile','--target',str(TARGET)]
    result={'status':'FAILED_NO_AUTOMATIC_RETRY','job_id':os.environ['SLURM_JOB_ID'],'gpu_seconds':0,'network_downloads_allowed':False,'official_commit':native_commit}
    try:
        wheels=[str(cache/p['filename']) for p in spec['packages'] if p['distribution_kind']=='bdist_wheel']
        sdists=[str(cache/p['filename']) for p in spec['packages'] if p['distribution_kind']=='sdist']
        run('wheel_install',pip+wheels,timeout=300)
        if sdists:run('sdist_install',pip+sdists,timeout=300)
        sources=[]
        for source in spec['source_repositories']:
            archive=ROOT/spec['new_source_cache']/(source['repository'].replace('/','_')+'_'+source['commit']+'.zip')
            dest=ROOT/'.cache/sources/geoquery_native_build_v1'/source['repository'].split('/')[1]
            extract_source(archive,dest,source['repository'],source['commit']);sources.append(str(dest))
        run('pinned_source_install',pip+sources,timeout=600)
        # Compile the official renderer in a new build cache, on CPU, for A40.
        run('renderer_cpu_build',[sys.executable,'-B','-c','from gsplat.cuda import _backend; assert _backend._C is not None; print(_backend._C.__file__)'],timeout=600)
        # Native entry itself, with no project training adapter and no model init.
        run('native_cli_help',[sys.executable,'-B','examples_geoquery/gsplat/train_geoquery_gsplat.py','default','--help'],cwd=VENDOR,timeout=120)
        run('room_native_parser',[sys.executable,'-B',str(ROOT/'scripts/baseline_foundation_20261007/geoquery_native_room_parser.py')],timeout=120)
        result['status']='OFFLINE_NATIVE_IMPORT_BUILD_DATA_PASS_GPU_TRAINING_UNVERIFIED'
        result['packages']=[{'name':d.metadata['Name'],'version':d.version} for d in md.distributions(path=[str(TARGET)])]
        result['overlay_files_sha256']={str(p.relative_to(TARGET)):sha(p) for p in TARGET.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    finally:
        after=environment()
        save(OUT/'environment_after.json',after)
        result['base_unchanged']=before==after
        result['renderer_overlay_unchanged']=all(sha(RENDERER/file)==h for file,h in old_renderer.items())
        result['official_source_unchanged']=all(sha(ROOT/file)==h for file,h in prior['source_sha256'].items())
        if not all(result[k] for k in ('base_unchanged','renderer_overlay_unchanged','official_source_unchanged')):
            result['status']='PRESERVATION_FAILURE'
        save(OUT/'receipt.json',result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('packages','overlay_files_sha256')}))
    if result['status']!='OFFLINE_NATIVE_IMPORT_BUILD_DATA_PASS_GPU_TRAINING_UNVERIFIED':
        raise RuntimeError('Native preparation did not pass preservation checks')


if __name__=='__main__':main()
