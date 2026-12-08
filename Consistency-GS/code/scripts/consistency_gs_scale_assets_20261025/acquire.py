"""Bounded, resumable CPU-only acquisition. No model execution or Slurm calls."""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, struct, threading, time, urllib.request, zlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/consistency_gs_scale_assets_20261025'
RAW = ROOT / 'data/raw/consistency_gs_scale_20261025'
LOCK = threading.Lock()
CAP = 6_000_000_000  # Operational safety bound, not an extension of any old run's ledger.

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8');os.replace(q,p)

def build():
    scenes=[]; tasks=[]
    # Roles fixed before fetching image pixels or evaluating any quality metric.
    spec=[('mip360','bicycle','images_4','train'),('mip360','bonsai','images_2','train'),
          ('mip360','counter','images_2','train'),('mip360','garden','images_4','train'),
          ('mip360','stump','images_4','train'),('mip360_extra','flowers','images_4','train'),
          ('mip360_extra','treehill','images_4','locked_evaluation'),
          ('tandt_db','db/drjohnson','images','train'),('tandt_db','db/playroom','images','locked_evaluation'),
          ('tandt_db','tandt/truck','images','train'),('tandt_db','tandt/train','images','locked_evaluation')]
    for source,scene,images,role in spec:
        inv=json.loads((RUN/'planning'/f'{source}_index.json').read_text())
        selected=[x for x in inv['members'] if x['name'].startswith(scene+'/'+images+'/') or
                  (x['name'].startswith(scene+'/sparse/0/') and x['name'].endswith(('.bin','.txt')))]
        sid=scene.replace('/','_');frames=sum('/'+images+'/' in x['name'] for x in selected)
        assert frames>=60,(scene,frames)
        scenes.append(dict(scene=sid,source=source,role=role,image_directory=images,images=frames,
                           camera_source='publisher COLMAP SfM, not metric pose ground truth',
                           parent_7k='MISSING_NOT_TRAINED',qualification='RAW_CANDIDATE_PENDING_CAMERA_AUDIT'))
        for row in selected:
            suffix=row['name'][len(scene)+1:]
            tasks.append(dict(kind='zip_member',source=source,scene=sid,row=row,destination=sid+'/'+suffix))
    u='https://www.eth3d.net/data/facade_dslr_undistorted.7z'
    with urllib.request.urlopen(urllib.request.Request(u,method='HEAD'),timeout=30) as r:
        archive=dict(url=u,object_bytes=int(r.headers['Content-Length']),etag=r.headers.get('ETag'),
                     last_modified=r.headers.get('Last-Modified'))
    save(RUN/'planning/eth3d_facade_object.json',archive)
    scenes.append(dict(scene='eth3d_facade',source='ETH3D',role='locked_evaluation',
                       qualification='RAW_CANDIDATE_PENDING_CAMERA_AND_SEQUENCE_AUDIT',parent_7k='MISSING_NOT_TRAINED'))
    tasks.append(dict(kind='archive',source='eth3d_facade',scene='eth3d_facade',destination='_archives/facade_dslr_undistorted.7z'))
    expected=sum(t['row']['compressed_bytes']+512 for t in tasks if t['kind']=='zip_member')+archive['object_bytes']
    assert expected<4_000_000_000,expected
    plan=dict(status='ASSET_DOWNLOAD_ONLY',user_authorized_download=True,model_training_authorized_by_this_stage=False,
              gpu_jobs=0,old_train_scenes=['Re10k-1','DL3DV-2','Waymo-405841','S2-Barn'],
              historical_development=['kitchen','KITTI360'],historically_used_room='excluded from new scene pool',
              target_train_scenes=12,new_train_candidates=8,locked_evaluation_candidates=4,
              scenes=scenes,tasks=tasks,expected_network_bytes_upper_estimate=expected,
              operational_retry_cap_bytes=CAP,lpips=dict(net='vgg',backbone='VGG16',version='0.1',lpips=True,
              usage='EVALUATION_ONLY',training_loss=False,old_alex_results='PRESERVE_SEPARATELY_DO_NOT_RELABEL'),
              methods=['W0-Scale augmentation repair only','W5-Scale augmentation repair plus 5*RGB consistency'],
              sources=['https://jonbarron.info/mipnerf360/','https://github.com/graphdeco-inria/gaussian-splatting',
                       'https://www.eth3d.net/datasets','https://github.com/richzhang/PerceptualSimilarity'])
    p=RUN/'planning/acquisition.json'
    if p.exists():raise FileExistsError(p)
    save(p,plan);print(json.dumps(dict(tasks=len(tasks),new_scenes=len(scenes),expected_GB=expected/1e9)))

class Transfer:
    def __init__(self):
        self.ledger=RUN/'network_ledger.jsonl'
        self.used=sum(json.loads(x)['reserved_bytes'] for x in self.ledger.read_text().splitlines()) if self.ledger.exists() else 0
    def fetch(self,inv,start,end):
        assert 0<=start<=end<inv['object_bytes']
        n=end-start+1
        for attempt in range(3):
            with LOCK:
                if self.used+n>CAP:raise RuntimeError('NETWORK_CAP_REACHED')
                self.used+=n
                with self.ledger.open('a',encoding='utf8') as f:
                    f.write(json.dumps(dict(url=inv['url'],start=start,end=end,reserved_bytes=n,attempt=attempt,time=time.time()))+'\n');f.flush();os.fsync(f.fileno())
            headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
            if inv.get('etag'):headers['If-Match']=inv['etag']
            elif inv.get('last_modified') or inv.get('headers',{}).get('Last-Modified'):
                headers['If-Unmodified-Since']=inv.get('last_modified') or inv['headers']['Last-Modified']
            try:
                with urllib.request.urlopen(urllib.request.Request(inv['url'],headers=headers),timeout=60) as r:
                    if r.status!=206 or r.headers.get('Content-Range')!=f"bytes {start}-{end}/{inv['object_bytes']}":
                        raise ValueError('Exact HTTP range not honored; full archive body not consumed')
                    if inv.get('etag') and r.headers.get('ETag')!=inv['etag']:raise ValueError('Source identity changed')
                    data=r.read(n+1)
                if len(data)!=n:raise OSError('Truncated response')
                return data
            except Exception as e:
                with LOCK:
                    with (RUN/'network_failures.jsonl').open('a',encoding='utf8') as f:
                        f.write(json.dumps(dict(url=inv['url'],start=start,end=end,attempt=attempt,error=repr(e)))+'\n')
                if isinstance(e,ValueError) or attempt==2:raise
                time.sleep(5+5*attempt if 'eth3d' in inv['url'] else 1+attempt)

def safe_dest(rel):
    p=PurePosixPath(rel)
    if p.is_absolute() or '..' in p.parts or '\\' in rel:raise ValueError('Unsafe destination')
    out=RAW/rel
    if not out.resolve().is_relative_to(RAW.resolve()):raise ValueError('Destination escapes raw root')
    return out

def member(t,transfer):
    inv=json.loads((RUN/'planning'/(t['source']+'_index.json')).read_text());row=t['row']
    p=safe_dest(t['destination']);receipt=RUN/'receipts'/(hashlib.sha256(t['destination'].encode()).hexdigest()+'.json')
    if p.exists():
        data=p.read_bytes()
        if len(data)!=row['uncompressed_bytes'] or zlib.crc32(data)!=row['crc32']:raise ValueError('Existing file failed CRC')
        if receipt.exists() and json.loads(receipt.read_text())['sha256']!=hashlib.sha256(data).hexdigest():raise ValueError('Existing receipt changed')
    else:
        o=row['header_offset'];h=transfer.fetch(inv,o,o+29);v=struct.unpack('<IHHHHHIIIHH',h);nl,xl=v[-2:]
        if v[0]!=0x04034b50 or v[2]&1 or v[3]!=row['compression']:raise ValueError('ZIP header mismatch')
        body=transfer.fetch(inv,o+30,o+29+nl+xl+row['compressed_bytes'])
        if body[:nl].decode('utf8' if v[2]&0x800 else 'cp437')!=row['name']:raise ValueError('ZIP member name mismatch')
        payload=body[nl+xl:]
        if v[3]==8:
            z=zlib.decompressobj(-15);data=z.decompress(payload,row['uncompressed_bytes']+1)
            if not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError('Invalid deflate data')
        elif v[3]==0:data=payload
        else:raise ValueError('Unsupported ZIP compression')
        if len(data)!=row['uncompressed_bytes'] or zlib.crc32(data)!=row['crc32']:raise ValueError('Member CRC/size failed')
        p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial');tmp.write_bytes(data);os.replace(tmp,p)
    save(receipt,dict(destination=t['destination'],source=inv['url'],member=row['name'],bytes=len(data),
                      crc32=row['crc32'],sha256=hashlib.sha256(data).hexdigest()))

def archive(t,transfer):
    inv=json.loads((RUN/'planning/eth3d_facade_object.json').read_text());dest=safe_dest(t['destination'])
    mirror=RUN/'planning/eth3d_facade_mirror_v1.json'
    if mirror.exists():
        verified=json.loads(mirror.read_text())
        assert verified['object_bytes']==inv['object_bytes'] and verified['etag']==inv['etag']
        assert len(verified['mirror_identity_checks'])==3 and verified['TLS_certificate_verification']
        inv=verified
    receipt=RUN/'receipts/eth3d_facade_archive.json'
    if dest.exists() and receipt.exists():
        old=json.loads(receipt.read_text());assert dest.stat().st_size==old['bytes'] and digest(dest)==old['sha256'];return
    dest.parent.mkdir(parents=True,exist_ok=True);partial=dest.with_name(dest.name+'.partial')
    chunks=dest.parent/'facade_chunks';chunks.mkdir(exist_ok=True);block=8*1024*1024;size=inv['object_bytes']
    if partial.exists():
        # Preserve already downloaded contiguous bytes; all were obtained from pinned exact ranges.
        with partial.open('rb') as f:
            offset=0
            while True:
                b=f.read(block)
                if not b:break
                if len(b)!=min(block,size-offset):break
                p=chunks/f'{offset:012d}.part';rp=p.with_suffix('.json')
                if not p.exists():
                    p.write_bytes(b);save(rp,dict(sha256=hashlib.sha256(b).hexdigest(),origin='existing_contiguous_prefix'))
                offset+=len(b)
    def chunk(start):
        p=chunks/f'{start:012d}.part';rp=p.with_suffix('.json');end=min(size-1,start+block-1)
        if p.exists() and rp.exists():
            old=json.loads(rp.read_text())
            if p.stat().st_size==end-start+1 and digest(p)==old['sha256']:return p
            raise ValueError('ETH3D existing transport chunk changed')
        b=transfer.fetch(inv,start,end);tmp=p.with_suffix('.tmp');tmp.write_bytes(b);os.replace(tmp,p)
        save(rp,dict(start=start,end=end,sha256=hashlib.sha256(b).hexdigest()));return p
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:parts=list(pool.map(chunk,range(0,size,block)))
    assembled=dest.with_name(dest.name+'.assembled')
    with assembled.open('wb') as f:
        for p in parts:
            with p.open('rb') as src:
                for b in iter(lambda:src.read(block),b''):f.write(b)
    assert assembled.stat().st_size==size;os.replace(assembled,dest)
    save(receipt,dict(destination=t['destination'],source=inv['url'],etag=inv['etag'],bytes=dest.stat().st_size,sha256=digest(dest)))

def prefill_tandt(tasks,transfer):
    """All four scenes in this small archive are selected; amortize per-image HTTP latency."""
    import zipfile
    selected=[t for t in tasks if t['source']=='tandt_db']
    if all(safe_dest(t['destination']).exists() for t in selected):return
    inv=json.loads((RUN/'planning/tandt_db_index.json').read_text())
    dest=RAW/'_archives/tandt_db.zip';chunks=RAW/'_archives/tandt_db_chunks';chunks.mkdir(parents=True,exist_ok=True)
    size=inv['object_bytes'];block=8*1024*1024
    if not dest.exists():
        def chunk(start):
            p=chunks/f'{start:012d}.part';r=p.with_suffix('.json');end=min(size-1,start+block-1)
            if p.exists() and r.exists():
                old=json.loads(r.read_text())
                if p.stat().st_size==end-start+1 and digest(p)==old['sha256']:return p
                raise ValueError('Existing transport chunk changed')
            b=transfer.fetch(inv,start,end);tmp=p.with_suffix('.tmp');tmp.write_bytes(b);os.replace(tmp,p)
            save(r,dict(start=start,end=end,sha256=hashlib.sha256(b).hexdigest()));return p
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:parts=list(pool.map(chunk,range(0,size,block)))
        tmp=dest.with_suffix('.partial')
        with tmp.open('wb') as f:
            for p in parts:
                with p.open('rb') as src:
                    for b in iter(lambda:src.read(block),b''):f.write(b)
        assert tmp.stat().st_size==size;os.replace(tmp,dest)
    with zipfile.ZipFile(dest) as z:
        for t in selected:
            row=t['row'];p=safe_dest(t['destination'])
            info=z.getinfo(row['name'])
            assert info.CRC==row['crc32'] and info.file_size==row['uncompressed_bytes']
            data=p.read_bytes() if p.exists() else z.read(info)
            if len(data)!=row['uncompressed_bytes'] or zlib.crc32(data)!=row['crc32']:raise ValueError('Archive member CRC mismatch')
            if not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.partial');q.write_bytes(data);os.replace(q,p)
            rp=RUN/'receipts'/(hashlib.sha256(t['destination'].encode()).hexdigest()+'.json')
            save(rp,dict(destination=t['destination'],source=inv['url'],member=row['name'],bytes=len(data),
                        crc32=row['crc32'],sha256=hashlib.sha256(data).hexdigest()))
    save(RUN/'tandt_archive_transport.json',dict(status='PASS',reason='All four archive scenes requested; avoid per-member HTTP latency',
         archive_bytes=size,archive_sha256=digest(dest),previous_network_reservations_retained=True))

def run(workers=8):
    import msvcrt
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'download.lock').open('a+b') as guard:
        guard.seek(0);guard.write(b'0');guard.flush();guard.seek(0);msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        plan=json.loads((RUN/'planning/acquisition.json').read_text());transfer=Transfer();start=time.time()
        prefill_tandt(plan['tasks'],transfer)
        done=0;errors=[]
        def one(t):
            (member if t['kind']=='zip_member' else archive)(t,transfer);return t['destination']
        assert 1<=workers<=8
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            pending={pool.submit(one,t):t for t in plan['tasks']}
            for f in concurrent.futures.as_completed(pending):
                try:f.result();done+=1
                except Exception as e:errors.append(dict(task=pending[f]['destination'],error=repr(e)))
                if done%50==0 or errors:
                    save(RUN/'download_status.json',dict(completed=done,total=len(pending),errors=errors,
                         reserved_network_bytes=transfer.used,elapsed_seconds=time.time()-start))
        status=dict(status='DOWNLOADED' if not errors else 'PARTIAL_FAILED',completed=done,total=len(pending),
                    errors=errors,reserved_network_bytes=transfer.used,elapsed_seconds=time.time()-start)
        save(RUN/'download_status.json',status);print(json.dumps(status))
        if errors:raise RuntimeError('Asset acquisition incomplete; successful files preserved')

def resume_archive():
    import msvcrt
    with (RUN/'download.lock').open('a+b') as guard:
        guard.seek(0);msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        plan=json.loads((RUN/'planning/acquisition.json').read_text());transfer=Transfer()
        prior=json.loads((RUN/'download_status.json').read_text())
        assert prior['completed']==2423 and len(prior['errors'])==1
        assert prior['errors'][0]['task']=='_archives/facade_dslr_undistorted.7z'
        save(RUN/'download_status.json',dict(status='RECOVERING_ARCHIVE_ONLY',completed=2423,total=2424,
             previous_failure='repair_transport_v1/download_status.json',reserved_network_bytes=transfer.used))
        try:
            archive(next(t for t in plan['tasks'] if t['kind']=='archive'),transfer)
        except Exception as e:
            save(RUN/'download_status.json',dict(status='PARTIAL_FAILED',completed=2423,total=2424,
                 errors=[dict(task='_archives/facade_dslr_undistorted.7z',error=repr(e))],reserved_network_bytes=transfer.used))
            raise
        save(RUN/'download_status.json',dict(status='DOWNLOADED',completed=2424,total=2424,errors=[],
             reserved_network_bytes=transfer.used,recovered_failure='repair_transport_v1/download_status.json',
             recovered_scope='Missing ETH3D chunks only; official alternate hostname, TLS verification retained'))

if __name__=='__main__':
    import sys
    {'build':build,'download':run,'resume_archive':resume_archive}[sys.argv[1]]()
