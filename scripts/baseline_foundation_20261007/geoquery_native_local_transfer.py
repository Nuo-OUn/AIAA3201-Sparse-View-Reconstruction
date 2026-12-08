"""CPU transport fallback retaining the original300MB source-request ledger.

Only missing packages are fetched. Public room byte ranges are subdivided,
without changing their byte content. No automatic request retry is performed.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone,timedelta
import hashlib,io,json,os
from pathlib import Path
import shutil,tarfile,threading,time,urllib.request,zipfile
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
from geoquery_native_assets import decode_member,image_rows,ZIP_SIZE
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
REC=OUT/'transport_recovery_v1'
STAGE=ROOT/'data/staging/geoquery_native_transfer_v1'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(b):return hashlib.sha256(b).hexdigest()


def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2)


def main():
    frozen=read(REC/'frozen_hpc_receipt.json');plan=read(OUT/'native_assets_download_plan.json')
    if frozen['status']!='FROZEN_READY_LOCAL_CPU_RECOVERY' or sha((OUT/'native_assets_download_plan.json').read_bytes())!=frozen['original_plan_sha256']:
        raise ValueError('Frozen plan binding mismatch')
    if sha((OUT/'native_assets_download_approval.json').read_bytes())!=frozen['approval_sha256']:
        raise ValueError('Actual human approval binding mismatch')
    if STAGE.exists():raise FileExistsError('Preserve previous local recovery; no automatic restart')
    if shutil.disk_usage(ROOT).free<1_000_000_000:raise ValueError('Need1GB local transfer headroom')
    STAGE.mkdir(parents=True);payload=STAGE/'payload';payload.mkdir()
    jobs=[]
    for p in frozen['pending_packages']:
        jobs.append({'kind':'package','url':p['url'],'bytes':p['bytes'],'sha256':p['sha256'],
                     'relative_path':plan['new_package_cache']+'/'+p['filename']})
    for source in plan['source_repositories']:
        filename=source['repository'].replace('/','_')+'_'+source['commit']+'.zip'
        jobs.append({'kind':'source','url':source['url'],'bytes':source['max_bytes'],
                     'relative_path':plan['new_source_cache']+'/'+filename,'source':source})
    br=plan['room_range'];parts=[]
    for i,start in enumerate(range(br['start'],br['end']+1,4<<20)):
        end=min(start+(4<<20)-1,br['end']);parts.append(STAGE/'room_ranges'/f'{i:03d}.bin')
        jobs.append({'kind':'room_range','url':br['url'],'start':start,'end':end,'bytes':end-start+1,'chunk':i})
    reservation=frozen['prior_requests_reserved_bytes']+sum(j['bytes'] for j in jobs)
    if reservation!=frozen['maximum_cumulative_reservation'] or reservation>300_000_000:
        raise ValueError('Cumulative source requests exceed the approved cap')
    now=datetime.now(timezone(timedelta(hours=8)))
    save(REC/'local_start.json',{'started_beijing':now.isoformat(),'all_tasks':jobs,
        'prior_hpc_reserved':frozen['prior_requests_reserved_bytes'],'maximum_cumulative_reserved':reservation,
        'failed_requests_included':True,'workers':4,'automatic_retries':0,'hard_process_seconds':900,
        'estimated_cpu_download_minutes':[2,8],'estimated_hpc_transfer_minutes':[1,3],
        'planning_finish_beijing':[(now+timedelta(minutes=m)).isoformat() for m in (3,11)],
        'internal_transfer_bytes_recorded_separately':True,'gpu_seconds':0})
    # Hard process bound, including a response whose individual reads trickle.
    watchdog=threading.Timer(900,lambda:os._exit(124));watchdog.daemon=True;watchdog.start()
    begun=time.monotonic();files=[];errors=[]
    def fetch(index,job):
        record={'task':job,'started_utc':datetime.now(timezone.utc).isoformat()}
        save(REC/'local_requests'/f'{index:03d}_requested.json',record)
        headers={} if job['kind']!='room_range' else {'Range':f"bytes={job['start']}-{job['end']}"}
        req=urllib.request.Request(job['url'],headers=headers)
        with urllib.request.urlopen(req,timeout=35) as response:
            if job['kind']=='room_range' and (response.status!=206 or response.headers.get('Content-Range')!=f"bytes {job['start']}-{job['end']}/{ZIP_SIZE}"):
                raise ValueError('Exact original archive range required')
            chunks=[];count=0
            while count<job['bytes']:
                block=response.read(min(1<<18,job['bytes']-count))
                if not block:break
                chunks.append(block);count+=len(block)
        data=b''.join(chunks)
        if job['kind']!='source' and len(data)!=job['bytes']:raise ValueError('Incomplete payload')
        if job.get('sha256') and sha(data)!=job['sha256']:raise ValueError('Package hash mismatch')
        if job['kind']=='source':
            source=job['source'];prefix=source['repository'].split('/')[1]+'-'+source['commit']+'/'
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if any(not n.startswith(prefix) or '..' in Path(n).parts for n in z.namelist()) or z.testzip():
                    raise ValueError('Pinned source archive mismatch')
        target=parts[job['chunk']] if job['kind']=='room_range' else payload/job['relative_path']
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:f.write(data)
        result={'kind':job['kind'],'bytes':len(data),'sha256':sha(data),'relative_path':job.get('relative_path')}
        save(REC/'local_requests'/f'{index:03d}_received.json',result)
        return result
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(fetch,i,j):i for i,j in enumerate(jobs)}
            for future in as_completed(futures):
                try:files.append(future.result())
                except Exception as e:
                    error={'task':futures[future],'error':repr(e)};errors.append(error)
                    save(REC/'local_requests'/f'{futures[future]:03d}_failed.json',error)
        if errors:raise RuntimeError('No automatic retry; failed requests retained in cumulative budget')
        blob=b''.join(p.read_bytes() for p in parts)
        if len(blob)!=br['bytes']:raise ValueError('Whole room range incomplete')
        inventory=read(OUT/'reconfusion_room_inventory.json')
        for image in image_rows(inventory):
            data=decode_member(blob,br['start'],image)
            relative=plan['new_scene']+'/images_4/'+Path(image['name']).name
            target=payload/relative;target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:f.write(data)
            files.append({'kind':'image','relative_path':relative,'sha256':sha(data),'bytes':len(data)})
        entries=[f for f in files if f['relative_path'] is not None]
        tar_path=STAGE/'geoquery_native_recovery_v1.tar'
        with tarfile.open(tar_path,'x') as archive:
            for entry in entries:archive.add(payload/entry['relative_path'],arcname=entry['relative_path'],recursive=False)
        receipt={'status':'LOCAL_CPU_COMPLETE_READY_HPC_IMPORT','seconds':time.monotonic()-begun,
            'frozen_hpc_receipt_sha256':sha((REC/'frozen_hpc_receipt.json').read_bytes()),
            'original_plan_sha256':frozen['original_plan_sha256'],'files':entries,
            'source_requests_cumulative_reserved':reservation,'max_network_bytes':300_000_000,
            'source_received_this_transport':sum(f['bytes'] for f in files if f['kind']!='image'),
            'tar_bytes':tar_path.stat().st_size,'tar_sha256':sha(tar_path.read_bytes()),
            'internal_transfer_bytes_separate':tar_path.stat().st_size,'gpu_seconds':0,'errors':errors}
        save(REC/'local_receipt.json',receipt)
        print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))
    finally:
        watchdog.cancel()
        if errors:save(REC/'local_failure.json',{'errors':errors,'conservative_cumulative_reservation':reservation,'gpu_seconds':0})


if __name__=='__main__':main()
