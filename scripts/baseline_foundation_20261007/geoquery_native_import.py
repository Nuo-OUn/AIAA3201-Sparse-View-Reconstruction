"""Verify and import public CPU-transferred assets without replacing old files."""
import hashlib,json,os
from pathlib import Path,PurePosixPath
import tarfile,zlib

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
REC=OUT/'transport_recovery_v1'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('Use a CPU allocation for import verification')
    target=REC/'hpc_import.json'
    if target.exists():raise FileExistsError('Preserve previous import evidence')
    local=read(REC/'local_receipt.json');frozen=read(REC/'frozen_hpc_receipt.json');plan=read(OUT/'native_assets_download_plan.json')
    if local['status']!='LOCAL_CPU_COMPLETE_READY_HPC_IMPORT' or local['frozen_hpc_receipt_sha256']!=sha(REC/'frozen_hpc_receipt.json'):
        raise ValueError('Local transport/frozen ledger mismatch')
    if local['original_plan_sha256']!=sha(OUT/'native_assets_download_plan.json') or frozen['approval_sha256']!=sha(OUT/'native_assets_download_approval.json'):
        raise ValueError('Prepared plan or approval changed')
    if local['source_requests_cumulative_reserved']!=frozen['maximum_cumulative_reservation'] or local['source_requests_cumulative_reserved']>300_000_000:
        raise ValueError('Cumulative source budget exceeded')
    archive_path=ROOT/'data/staging/geoquery_native_recovery_v1.tar'
    if archive_path.stat().st_size!=local['tar_bytes'] or sha(archive_path)!=local['tar_sha256']:
        raise ValueError('Transferred archive differs from local verified bytes')
    expected={plan['new_package_cache']+'/'+p['filename']:{'bytes':p['bytes'],'sha256':p['sha256']} for p in frozen['pending_packages']}
    for source in plan['source_repositories']:
        expected[plan['new_source_cache']+'/'+source['repository'].replace('/','_')+'_'+source['commit']+'.zip']={'max_bytes':source['max_bytes']}
    for image in read(OUT/'reconfusion_room_inventory.json')['room_files']:
        if '/images_4/' in image['name']:
            expected[plan['new_scene']+'/images_4/'+PurePosixPath(image['name']).name]={'bytes':image['bytes'],'crc32':image['crc32']}
    manifest={f['relative_path']:f for f in local['files']}
    if len(manifest)!=len(local['files']) or set(manifest)!=set(expected):raise ValueError('Transfer member set differs from approved assets')
    files=[]
    with tarfile.open(archive_path,'r') as archive:
        members=archive.getmembers()
        if len(members)!=len(expected) or {m.name for m in members}!=set(expected):raise ValueError('Unexpected archive members')
        for member in members:
            rule=expected[member.name];declared=manifest[member.name]
            if not member.isfile() or member.size!=declared['bytes'] or member.size>rule.get('bytes',rule.get('max_bytes',0)):
                raise ValueError('Archive member type/length mismatch')
            data=archive.extractfile(member).read()
            digest=hashlib.sha256(data).hexdigest()
            if digest!=declared['sha256'] or (rule.get('sha256') and rule['sha256']!=digest):raise ValueError('Asset SHA mismatch')
            if 'crc32' in rule and zlib.crc32(data)!=rule['crc32']:raise ValueError('Official image CRC mismatch')
            destination=ROOT/member.name
            allowed=[ROOT/plan[k] for k in ('new_package_cache','new_source_cache','new_scene')]
            if not any(destination.resolve().is_relative_to(base.resolve()) for base in allowed):raise ValueError('Destination path escaped asset roots')
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists():
                if sha(destination)!=digest:raise ValueError('Refuse to replace an existing different file')
            else:
                with destination.open('xb') as f:f.write(data)
            files.append({'path':member.name,'sha256':digest})
    for item in frozen['retained_packages']:
        path=ROOT/plan['new_package_cache']/item['filename']
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError('Previously retained package changed')
        files.append({'path':str(path.relative_to(ROOT)),'sha256':item['sha256']})
    result={'status':'ASSETS_DOWNLOADED_NOT_INSTALLED_OR_TRAINED','job_id':os.environ['SLURM_JOB_ID'],
       'files':files,'source_requests_cumulative_reserved':local['source_requests_cumulative_reserved'],
       'max_network_bytes':300_000_000,'gpu_seconds':0,'local_receipt_sha256':sha(REC/'local_receipt.json'),
       'old_download_job':'12943493 cancelled for slow egress; all its reservations retained',
       'internal_transfer_bytes_separate':local['tar_bytes'],'training_executed':False}
    with target.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='files'}))


if __name__=='__main__':main()
