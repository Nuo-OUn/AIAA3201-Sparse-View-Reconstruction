"""Bounded category-parallel RGB continuation of the frozen CO3D downloader.

Library only: never acquires/replaces the outer HPC lock, never resamples, and
never starts downloads when imported or executed. The new fallback wrapper must
hold fetch.lock and pass a live-lock callback and a monotonic global deadline.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import struct
import threading
import time
import types
import urllib.request
import zlib

import co3d_full_assets as source

_LEDGER_LOCK = threading.RLock()
_CACHE_LOCKS = {}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_lock(path):
    key = os.path.normcase(str(path.resolve()))
    with _LEDGER_LOCK:
        return _CACHE_LOCKS.setdefault(key, threading.Lock())


class ParallelTransfer:
    """Original cache schema plus shared, durable, bounded reservation ledger."""
    def __init__(self, cap, *, deadline_monotonic, lock_alive, opener=None, clock=time.monotonic):
        need(isinstance(cap,int) and cap>0, 'Invalid cap')
        need(callable(lock_alive) and math.isfinite(deadline_monotonic), 'Live outer-lock callback and deadline required')
        self.cap, self.deadline, self.lock_alive = cap, deadline_monotonic, lock_alive
        self.clock = clock
        self.opener = opener or source.open_bounded
        self.log = source.BASE/'network_reservations.jsonl'
        self.stopped = threading.Event()
        # A missing ledger must never silently reset earlier failed reservations.
        with _LEDGER_LOCK:
            self.spent = self._read_spent()

    def _read_spent(self):
        need(self.log.is_file(), 'Existing shared reservation ledger is required')
        total = 0
        for line in self.log.read_text(encoding='utf8').splitlines():
            row = json.loads(line)  # Partial/corrupt lines fail closed.
            count = row['reserved_bytes']
            need(type(count) is int and count>0, 'Invalid reservation amount')
            if all(k in row for k in ('start','end')):
                need(row['end']-row['start']+1==count, 'Reservation/range mismatch')
            total += count
        need(total<=self.cap, 'Existing ledger already exceeds cap')
        return total

    def guard(self, *, new_request=False):
        if self.stopped.is_set():
            raise RuntimeError('PARALLEL_STOP: another worker failed; no new requests')
        if not self.lock_alive():
            self.stopped.set()
            raise RuntimeError('Outer HPC download lock lost')
        remaining = self.deadline-self.clock()
        if remaining<=0 or (new_request and remaining<100):
            self.stopped.set()
            raise TimeoutError('CPU deadline reached or fewer than100s remain before new request')
        return remaining

    def read_spent(self):
        with _LEDGER_LOCK:
            self.spent = self._read_spent()
            return self.spent

    def _reserve(self, count, identity):
        with _LEDGER_LOCK:
            self.guard(new_request=True)
            self.spent = self._read_spent()
            if self.spent+count>self.cap:
                self.stopped.set()
                raise RuntimeError(f'DOWNLOAD_CAP_STOP: reserved={self.spent}; next={count}; cap={self.cap}')
            # Flush before opening the request. Failed and interrupted requests
            # retain the entire reservation, exactly like the original ledger.
            with self.log.open('a',encoding='utf8') as stream:
                stream.write(json.dumps({'reserved_bytes':count,**identity})+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            self.spent += count

    def get(self, url, start, end, size, etag, name):
        try:
            return self._get(url,start,end,size,etag,name)
        except BaseException:
            self.stopped.set()
            raise

    def _get(self, url, start, end, size, etag, name):
        self.guard()
        need(etag and all(type(x) is int for x in (start,end,size)) and 0<=start<=end<size,
             'Invalid pinned request')
        need(name and PurePosixPath(name).name==name and '/' not in name and '\\' not in name,
             'Unsafe cache name')
        path = source.CACHE/name
        receipt = path.with_suffix(path.suffix+'.json')
        identity = dict(url=url,start=start,end=end,size=size,etag=etag)
        count = end-start+1
        with _cache_lock(path):
            self.guard()
            need(not path.is_symlink() and not receipt.is_symlink(), 'Symlinked cache is forbidden')
            if path.exists()!=receipt.exists():
                raise FileExistsError('Orphaned cache; no request made; retain for explicit recovery')
            if path.exists():
                old=source.read(receipt)
                data=path.read_bytes()
                need(old['request']==identity and old['sha256']==source.sha(data)
                     and old['bytes']==len(data)==count, 'Cached request identity/hash changed')
                return data
            self._reserve(count,identity)
            # Recheck immediately before opening; if another worker has failed,
            # this already-durable reservation remains charged but no I/O starts.
            remaining=self.guard(new_request=True)
            request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','If-Match':etag,
                                                        'Accept-Encoding':'identity'})
            with self.opener(request,timeout=min(90.,remaining-10.)) as response:
                need(response.status==206 and response.headers.get('Content-Range')==f'bytes {start}-{end}/{size}'
                     and response.headers.get('ETag')==etag, 'Pinned bounded Range/ETag not honored; body not read')
                need(response.headers.get('Content-Length')==str(count)
                     and response.headers.get('Content-Encoding','identity')=='identity',
                     'Exact unencoded Content-Length required; body not read')
                data=response.read(count)  # Never probe/read a byte beyond reservation.
            need(len(data)==count,'Truncated response; failed reservation retained')
            path.parent.mkdir(parents=True,exist_ok=True)
            # No new source request is made after failure. A successful already
            # in-flight request may still safely finish its verified cache write.
            with path.open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            source.save(receipt,{'request':identity,'sha256':source.sha(data),'bytes':len(data)})
            return data

    def guarded_head(self, request, timeout):
        try:
            need(request.get_method()=='HEAD','Archive metadata hook accepts HEAD only')
            remaining=self.guard(new_request=True)
            # Frozen NoRedirect opener; archive_index reads headers only and
            # consumes no HEAD body. GET bodies always pass through get().
            return self.opener(request,timeout=min(float(timeout),remaining-10.))
        except BaseException:
            self.stopped.set()
            raise


def archive_index_with_guard(transfer):
    """Reuse exact original function bytecode without monkeypatching its module."""
    original=source.archive_index
    scope=dict(original.__globals__)
    scope['open_bounded']=transfer.guarded_head
    return types.FunctionType(original.__code__,scope,original.__name__,original.__defaults__,original.__closure__)


def validate_context(approval):
    plan=source.read(source.BASE/'download_plan.json')
    approved=source.read(approval)
    plan_sha=file_sha(source.BASE/'download_plan.json')
    need(approved.get('human_user_authorized') is True and bool(approved.get('issued_at'))
         and approved.get('plan_sha256')==plan_sha and approved.get('max_network_bytes')==source.CAP,
         'Exact dated approval bound to unchanged plan and4GB cap required')
    for name,digest in plan['source_sha256'].items():
        need(file_sha(source.ROOT/name)==digest,'Frozen source changed: '+name)
    selection=source.read(source.BASE/'selection.json')
    need(selection['categories']==plan['categories'] and len(plan['categories'])==len(set(plan['categories']))==41,
         'Frozen category coverage changed')
    selected=selection['selected'];keys=[(r['category'],r['sequence']) for r in selected]
    need(len(keys)==len(set(keys)), 'Duplicate selected sequence')
    need((selection['sequence_count'],selection['frame_count'],selection['pair_count'])
         ==(len(selected),10*len(selected),45*len(selected)), 'Frozen selection counts invalid')
    annotations=source.BASE/'annotations'
    for category in plan['categories']:
        marker=source.read(annotations/(category+'.complete.json'))
        expected={category+'_'+subset+'.jgz' for subset in ('train','test')}
        need(set(marker)==expected,'Incomplete annotation marker: '+category)
        for name,digest in marker.items():
            need(file_sha(annotations/name)==digest,'Verified annotation changed: '+name)
    order={c:i for i,c in enumerate(plan['categories'])}
    need(all(r['category'] in order for r in selected), 'Unknown selected category')
    need([order[r['category']] for r in selected]==sorted(order[r['category']] for r in selected),
         'Selected category order changed')
    for row in selected:
        need(len(row['filenames'])==len(row['frame_indices'])==10 and len(set(row['frame_indices']))==10,
             'Selected frame count/index uniqueness changed')
        for name in row['filenames']:
            parts=PurePosixPath(name).parts
            need(not PurePosixPath(name).is_absolute() and '..' not in parts
                 and len(parts)>=4 and parts[:3]==(row['category'],row['sequence'],'images'), 'Unsafe/mismatched selected RGB path')
    return plan,selection,plan_sha


def download_category(category, selection, links, transfer):
    """Original archive/member order and exact local-header/CRC/image checks."""
    try:
        wanted={f for r in selection['selected'] if r['category']==category for f in r['filenames']}
        files=[];index=archive_index_with_guard(transfer)
        for url in links[category][1:]:
            transfer.guard()
            if not wanted:
                break
            meta,members=index(transfer,url)
            for member in members:
                if member.filename not in wanted:
                    continue
                transfer.guard()
                name=member.filename
                path=source.RAW/name
                need(not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts
                     and not member.flag_bits&1 and path.resolve().is_relative_to(source.RAW.resolve()),
                     'Invalid selected member path/flags')
                tag=source.sha((url+'|'+name).encode());pos=member.header_offset
                header=transfer.get(url,pos,pos+29,meta['size'],meta['etag'],tag+'.header')
                fields=struct.unpack('<4s5H3L2H',header)
                need(fields[0]==b'PK\x03\x04' and fields[3]==member.compress_type and not fields[2]&1,
                     'Local ZIP header mismatch')
                overhead=30+fields[-2]+fields[-1]
                payload=transfer.get(url,pos+30,pos+overhead+member.compress_size-1,
                                     meta['size'],meta['etag'],tag+'.payload')
                need(payload[:fields[-2]].decode('utf8' if fields[2]&0x800 else 'cp437')==name,
                     'Local/central filename mismatch')
                compressed=payload[overhead-30:]
                data=zlib.decompress(compressed,-15) if member.compress_type==8 else compressed if member.compress_type==0 else None
                need(data is not None and len(data)==member.file_size and zlib.crc32(data)&0xffffffff==member.CRC,
                     'Selected RGB size/CRC mismatch')
                from PIL import Image
                with Image.open(io.BytesIO(data)) as image:
                    image.load();need(image.mode=='RGB','Unexpected selected image mode')
                source.materialize(path,data)
                files.append({'name':name,'sha256':source.sha(data),'bytes':len(data),
                              'source_url':url,'etag':meta['etag'],'crc32':member.CRC})
                wanted.remove(name)
        need(not wanted,'Missing selected frames; category may not be silently omitted')
        return files
    except BaseException:
        transfer.stopped.set()
        raise


def validate_coverage(files, selection):
    wanted={f for row in selection['selected'] for f in row['filenames']}
    names=[row['name'] for row in files]
    need(len(names)==len(set(names)) and set(names)==wanted, 'Missing/duplicate/extra RGB coverage')
    for row in files:
        path=source.RAW/row['name']
        need(path.is_file() and not path.is_symlink() and path.stat().st_size==row['bytes']
             and file_sha(path)==row['sha256'],'Final materialized RGB hash mismatch: '+row['name'])


def fetch_rgb_parallel(approval, *, deadline_monotonic, lock_alive, max_workers=16):
    """Called only by a new outer fallback holding the remote HPC fetch.lock.

    Exceptions are terminal for this call: pending futures are cancelled, active
    requests finish bounded reads, verified artifacts stay reusable, and no
    complete.json is emitted. Never retries a failed request automatically.
    """
    need(type(max_workers) is int and 1<=max_workers<=16,'Concurrency must be1..16 categories')
    transfer=ParallelTransfer(source.CAP,deadline_monotonic=deadline_monotonic,lock_alive=lock_alive)
    transfer.guard()
    plan,selection,plan_sha=validate_context(approval)
    executor_sha=file_sha(__file__)
    selection_sha=file_sha(source.BASE/'selection.json')
    complete=source.BASE/'complete.json'
    if complete.exists():
        old=source.read(complete)
        need(old['status']=='ALL_SELECTED_INPUTS_VERIFIED' and old['plan_sha256']==plan_sha
             and all(old[k]==selection[k] for k in selection),'Existing completion identity changed')
        validate_coverage(old['files'],selection)
        return old  # Immutable existing evidence; do not replace its executor.
    links=source.read(source.PRIOR/'sources/co3d_links.json')['full']
    results={};failures=[];futures={}
    pool=ThreadPoolExecutor(max_workers=max_workers,thread_name_prefix='co3d-rgb')
    try:
        futures={pool.submit(download_category,c,selection,links,transfer):c for c in plan['categories']}
        for future in as_completed(futures):
            category=futures[future]
            try:
                results[category]=future.result()
            except BaseException as error:
                transfer.stopped.set()
                failures.append({'category':category,'error':type(error).__name__+': '+str(error)})
                for pending in futures:
                    pending.cancel()
    except BaseException:
        transfer.stopped.set()
        for pending in futures:
            pending.cancel()
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    if failures:
        raise RuntimeError(json.dumps({'status':'PARTIAL_OR_FAILED','failures':failures,
             'completed_categories_in_frozen_order':[c for c in plan['categories'] if c in results],
             'network_reserved_bytes':transfer.read_spent(),'no_automatic_retry':True}))
    transfer.guard()
    need(set(results)==set(plan['categories']),'Incomplete parallel category coverage')
    # Completion order cannot affect the stored order. Each worker preserves the
    # serial downloader's archive order and central-directory member order.
    files=[row for category in plan['categories'] for row in results[category]]
    validate_coverage(files,selection)
    transfer.guard()
    need(file_sha(__file__)==executor_sha and file_sha(source.BASE/'selection.json')==selection_sha
         and file_sha(source.BASE/'download_plan.json')==plan_sha, 'Executor/selection/plan changed during parallel fetch')
    result={'status':'ALL_SELECTED_INPUTS_VERIFIED',**selection,'files':files,
        'network_reserved_bytes':transfer.read_spent(),'raw_root':str(source.RAW),
        'annotations':str(source.BASE/'annotations'),'plan_sha256':plan_sha,
        'executor_sha256':executor_sha,'executor':'co3d_parallel_rgb.py',
        'source_script_sha256':file_sha(source.__file__),'selection_sha256':selection_sha,
        'parallel_category_limit':max_workers,'selection_recomputed':False,
        'validation_needed_before_GPU':'Independent HPC native annotation/RNG/frame replay and frozen input hash gate required; this downloader reports no model score.'}
    source.save(complete,result)
    return result


if __name__=='__main__':
    print('Library only. No network started. Call fetch_rgb_parallel from an approved new fallback wrapper holding the HPC lock.')
