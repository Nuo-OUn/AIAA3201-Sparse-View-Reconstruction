"""Approved, immutable HTTP-range extraction for the pinned native Omega Sintel evaluator.

Default/--plan is entirely offline. Download requires --download and either an
explicit --approved-sintel-download flag or a matching --approval-receipt.
Does not invoke preparation, inference, change an environment, or modify a vendor.
"""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import threading
import urllib.request
import uuid
import zlib

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
INVENTORY = BASE / 'neural_official_plan'
DEST_REL = 'data/raw/official_validation/neural/sintel_source'
RECEIPTS = BASE / 'neural_official_plan/sintel_fetch'
REVISION = '8304a6a05a71c5099eff2c2fb729858c6b018711'
FRAME_MAP_SHA = '1eb6afd92193c469e37d119d9a93a3badfcc63fe3af0f871f894376b2ba43318'
INDEX_SHA = {
    'MPI-Sintel-training_images.zip': 'fd0646f9c0d80c2b182bdc7c54a96f2e32208e0af386ee4b22a59636abf07bb5',
    'MPI-Sintel-depth-training-20150305.zip': 'f1c75c6066560fb038d537b3d41cc95358e5093bdf61a8136857b11ed9d7e745',
}
EXPECTED = {'alley_1': (110, 48165844, 50862446),
            'full_official_sintel': (1648, 684193600, 735236308)}


def digest(data): return hashlib.sha256(data).hexdigest()


def canonical_hash(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode())


def json_load(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def safe_name(name):
    parts = PurePosixPath(name).parts
    if not name or '\\' in name or ':' in name or name.startswith('/') or any(p in ('..', '.') for p in name.split('/')) or not parts:
        raise ValueError('Unsafe archive member name: '+name)
    if not re.fullmatch(r'training/(clean|camdata_left|depth)/[a-z]+_[0-9]+/frame_[0-9]{4}\.(png|cam|dpt)', name):
        raise ValueError('Unexpected native Sintel layout: '+name)
    return parts


def destination(root, name):
    parts = safe_name(name)
    root = root.resolve()
    target = root.joinpath(*parts)
    # Reject symlinks even when they resolve inside the root: none are needed here.
    cursor = root
    for part in parts:
        cursor = cursor / part
        if cursor.is_symlink(): raise ValueError('Symlink in destination path: '+str(cursor))
    if not target.resolve().is_relative_to(root):
        raise ValueError('Destination escapes dedicated dataset root')
    return target


def build_plan(scope):
    frame_path = INVENTORY/'sources/vggt-omega/eval/frames/sintel.json'
    if digest(frame_path.read_bytes()) != FRAME_MAP_SHA: raise ValueError('Official frame map changed')
    frame_map = json_load(frame_path)
    scenes = ['alley_1'] if scope == 'alley_1' else list(frame_map)
    old = json_load(INVENTORY/'remote_metadata.json')
    old_name = 'smoke_alley_1' if scope == 'alley_1' else scope
    original_names = next(x['member_names'] for x in old['sintel_selective_rawroot_inventory'] if x['scope'] == old_name)
    selected = []; archives = {}
    for archive, expected_sha in INDEX_SHA.items():
        path = INVENTORY/(archive+'.index.json')
        if digest(path.read_bytes()) != expected_sha: raise ValueError('Pinned ZIP directory inventory changed: '+archive)
        index = json_load(path)
        expected_url = f'https://huggingface.co/datasets/KevinConnorLee/Sintel/resolve/{REVISION}/{archive}'
        if index['url'] != expected_url or not index.get('etag'): raise ValueError('Archive identity missing or changed')
        ordered = sorted(index['members'], key=lambda x:x['header_offset'])
        if len({x['name'] for x in ordered}) != len(ordered): raise ValueError('Duplicate archive names')
        if len({x['header_offset'] for x in ordered}) != len(ordered): raise ValueError('Duplicate local header offsets')
        archives[archive] = {k:index[k] for k in ('url','size','etag')}
        archives[archive]['index_sha256'] = expected_sha
        hf = json_load(INVENTORY/'sources/sintel_tree.json')
        hf_row = next(x for x in hf if x['path'] == archive)
        if hf_row['size'] != index['size'] or '"'+hf_row['xetHash']+'"' != index['etag']:
            raise ValueError('Pinned Hugging Face metadata does not match HTTP archive identity')
        archives[archive]['published_lfs_sha256'] = hf_row['lfs']['oid']
        archives[archive]['archive_sha256_verified_by_full_download'] = False
        for i, row in enumerate(ordered):
            name = row['name']
            want = any(f'training/clean/{s}/' in name or f'training/camdata_left/{s}/' in name or
                       (f'training/depth/{s}/' in name and PurePosixPath(name).name in {f'frame_{k+1:04d}.dpt' for k in frame_map[s]}) for s in scenes)
            if not want: continue
            safe_name(name)
            if i+1 >= len(ordered): raise ValueError('Selected final archive member has no bounded successor')
            start = row['header_offset']; end = ordered[i+1]['header_offset']-1
            overhead = end+1-start-row['compressed_bytes']
            if not (30+len(name.encode()) <= overhead <= 131072): raise ValueError('Unexpected local ZIP overhead')
            if row['compression'] not in (0,8) or not (0 <= start <= end < index['size']): raise ValueError('Unsupported or invalid range')
            if row['bytes'] > 16*1024*1024 or row['compressed_bytes'] > 16*1024*1024: raise ValueError('Unexpected member size')
            selected.append(dict(row, archive=archive, start=start, end=end, range_bytes=end+1-start))
    if len({x['name'] for x in selected}) != len(selected): raise ValueError('Duplicate cross-archive destination')
    if set(x['name'] for x in selected) != set(original_names): raise ValueError('Subset differs from original approved-planning inventory')
    totals = (len(selected),sum(x['compressed_bytes'] for x in selected),sum(x['bytes'] for x in selected))
    if totals != EXPECTED[scope]: raise ValueError('Subset totals changed')
    layout=[]
    for scene in scenes:
        names=[x['name'] for x in selected if f'/{scene}/' in x['name']]
        rgb=sorted(PurePosixPath(n).stem for n in names if '/clean/' in n)
        cam=sorted(PurePosixPath(n).stem for n in names if '/camdata_left/' in n)
        depth=sorted(PurePosixPath(n).stem for n in names if '/depth/' in n)
        if rgb != cam or rgb != [f'frame_{k:04d}' for k in range(1,len(rgb)+1)]: raise ValueError('Native image enumeration/camera correspondence is not contiguous')
        expected_depth=sorted(f'frame_{k+1:04d}' for k in frame_map[scene])
        if depth != expected_depth or max(frame_map[scene]) >= len(rgb): raise ValueError('Selected depth or index mismatch')
        layout.append({'scene':scene,'all_rgb':len(rgb),'all_cameras':len(cam),'selected_depth':len(depth),
                       'official_indices':frame_map[scene], 'prepared_selected_names':[f'{k:05d}.png' for k in frame_map[scene]]})
    core={'schema':1,'scope':scope,'dataset_revision':REVISION,'destination_relative':DEST_REL,
          'script_sha256':digest(Path(__file__).read_bytes()),'official_frame_map_sha256':FRAME_MAP_SHA,
          'archives':archives,'files':sorted(selected,key=lambda x:x['name']),'layout':layout,
          'member_count':totals[0],'compressed_member_bytes':totals[1],'uncompressed_bytes':totals[2],
          'exact_http_range_bytes':sum(x['range_bytes'] for x in selected),
          'native_prepare_unmodified':True,'no_image_depth_payload_read_during_plan':True,
          'network_bytes_during_plan':0,'gpu_seconds':0,
          'caveat':'Full archive SHA256 is recorded from pinned HF metadata, not recomputed. Exact-range responses are bound by pinned revision, matching ETag/length and If-Match; extracted members verified by CRC32 and recorded SHA256.'}
    return dict(core,plan_sha256=canonical_hash(core))


def check_approval(args, plan):
    if args.approved_sintel_download:
        return {'mechanism':'explicit_cli_flag','scope':plan['scope'],'plan_sha256':plan['plan_sha256']}
    if not args.approval_receipt: raise PermissionError('Download needs --approved-sintel-download or a matching approval receipt')
    approval=json_load(args.approval_receipt)
    if approval.get('approved') is not True or approval.get('scope') != plan['scope'] or approval.get('plan_sha256') != plan['plan_sha256']:
        raise PermissionError('Approval must bind approved=true, exact scope and current plan_sha256')
    if approval.get('approved_by') != 'user' or not isinstance(approval.get('authorization_evidence'),str) or not approval['authorization_evidence'].strip():
        raise PermissionError('Approval receipt must record actual user authorization evidence')
    return {'mechanism':'receipt','path':str(Path(args.approval_receipt).resolve()),'sha256':digest(Path(args.approval_receipt).read_bytes()),'scope':plan['scope'],'plan_sha256':plan['plan_sha256']}


def decode_member(block, row):
    if len(block) != row['range_bytes'] or len(block) < 30: raise ValueError('Truncated or excess range')
    header=struct.unpack_from('<4s5H3L2H',block)
    if header[0] != b'PK\x03\x04' or header[2]&1 or header[3] != row['compression']: raise ValueError('Invalid/encrypted/mismatched local ZIP header')
    name_len,extra_len=header[-2:]; offset=30+name_len+extra_len
    if offset+row['compressed_bytes'] > len(block): raise ValueError('ZIP local header outside member range')
    name=block[30:30+name_len].decode('utf-8' if header[2]&0x800 else 'cp437')
    if name != row['name']: raise ValueError('Local member identity mismatch')
    if not header[2]&8 and (header[6],header[7],header[8]) != (row['crc32'],row['compressed_bytes'],row['bytes']):
        raise ValueError('Local/central size or CRC mismatch')
    compressed=block[offset:offset+row['compressed_bytes']]
    if row['compression']==8:
        dec=zlib.decompressobj(-15);data=dec.decompress(compressed,row['bytes']+1)
        if not dec.eof or dec.unconsumed_tail or dec.unused_data: raise ValueError('Invalid bounded deflate stream')
    elif row['compression']==0:data=compressed
    else:raise ValueError('Unsupported compression')
    if len(data)!=row['bytes'] or zlib.crc32(data)!=row['crc32']: raise ValueError('Extracted size/CRC mismatch')
    return data


def read_verified_range(archive, row, opener=None):
    """Reject ignored ranges or identity changes before reading any response body."""
    if opener is None:opener=urllib.request.urlopen
    start,end=row['start'],row['end']
    req=urllib.request.Request(archive['url'],headers={'Range':f'bytes={start}-{end}','If-Match':archive['etag'],'Accept-Encoding':'identity'})
    with opener(req,timeout=90) as response:
        if response.status!=206 or response.headers.get('Content-Range')!=f"bytes {start}-{end}/{archive['size']}" or response.headers.get('ETag')!=archive['etag']:
            raise ValueError('Exact bounded range/archive identity not honored; full archive refused')
        return response.read(row['range_bytes']+1)


def verify_existing(path, row, known_sha=None):
    if not path.is_file() or path.is_symlink(): raise ValueError('Existing member is not a regular file')
    data=path.read_bytes()
    if len(data)!=row['bytes'] or zlib.crc32(data)!=row['crc32']: raise ValueError('Existing content differs; refusing to overwrite: '+str(path))
    value=digest(data)
    if known_sha is not None and value != known_sha: raise ValueError('Existing member SHA256 differs from retained receipt')
    return value


def verify_layout(root, plan, complete=False):
    """Extra files could change native glob ordering; allow only planned members."""
    expected={}
    for row in plan['files']:
        target=destination(root,row['name'])
        expected.setdefault(target.parent,set()).add(target.name)
    for directory,names in expected.items():
        actual={x.name for x in directory.iterdir()} if directory.exists() else set()
        if actual-names:raise ValueError('Unexpected files alter native preparation layout: '+str(directory))
        if complete and actual!=names:raise ValueError('Incomplete native preparation layout: '+str(directory))


def publish(root, row, data):
    target=destination(root,row['name']);target.parent.mkdir(parents=True,exist_ok=True)
    target=destination(root,row['name'])
    if target.exists():
        if verify_existing(target,row) != digest(data): raise ValueError('Race: existing content differs')
        return
    staging=root/'.download_staging';staging.mkdir(exist_ok=True)
    if staging.is_symlink() or not staging.resolve().is_relative_to(root.resolve()): raise ValueError('Unsafe staging path')
    temp=staging/(uuid.uuid4().hex+'.partial')
    with temp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    try:
        try:os.link(temp,target)  # Atomic publish without replacing an existing member.
        except FileExistsError:
            if verify_existing(target,row) != digest(data): raise ValueError('Race: destination changed before publication')
    finally:
        # Only the private temporary created above is removed; published old files are untouched.
        temp.unlink()


def download(plan, authorization, workers):
    if os.name!='posix' or str(ROOT.resolve()) not in ('/hpc2ssd/JH_DATA/spooler/hyan904/Project_4','/hpc2hdd/home/hyan904/project/Project_4'):
        raise RuntimeError('Download is restricted to the primary HPC project; local mirror is for plans only')
    # Metadata HEAD only, before creating a dataset directory or reading any RGB/depth.
    for archive,a in plan['archives'].items():
        req=urllib.request.Request(a['url'],method='HEAD',headers={'If-Match':a['etag']})
        with urllib.request.urlopen(req,timeout=30) as r:
            if r.status!=200 or r.headers.get('ETag')!=a['etag'] or int(r.headers.get('Content-Length','-1'))!=a['size']:
                raise ValueError('Remote archive identity changed: '+archive)
    root=ROOT/DEST_REL
    if root.is_symlink(): raise ValueError('Dataset root must not be a symlink')
    if not (ROOT/'data/raw/official_validation/neural').resolve().is_relative_to(ROOT.resolve()) or not root.resolve().is_relative_to((ROOT/'data/raw/official_validation/neural').resolve()): raise ValueError('Unsafe dataset root')
    # Reject any changed existing destination before starting requests, including later members.
    known={}
    for receipt in RECEIPTS.glob('attempts/*/files/*.json'):
        item=json_load(receipt)
        if item.get('dataset_revision')!=REVISION:continue
        old=known.setdefault(item['name'],item['sha256'])
        if old!=item['sha256']:raise ValueError('Retained member receipts conflict')
    for row in plan['files']:
        path=destination(root,row['name'])
        if path.exists():verify_existing(path,row,known.get(row['name']))
    verify_layout(root,plan)
    attempt=RECEIPTS/'attempts'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    (attempt/'files').mkdir(parents=True)
    (attempt/'plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf8')
    (attempt/'authorization.json').write_text(json.dumps(authorization,indent=2)+'\n',encoding='utf8')
    root.mkdir(parents=True,exist_ok=True)
    stop=threading.Event();results=[];errors=[];network_bytes={'read':0};byte_lock=threading.Lock()
    def fetch(row):
        if stop.is_set():raise RuntimeError('Stopped after another member failed')
        target=destination(root,row['name']);received=0
        if target.exists(): value=verify_existing(target,row,known.get(row['name']));state='reused_verified'
        else:
            a=plan['archives'][row['archive']]
            block=read_verified_range(a,row)
            received=len(block)
            with byte_lock:network_bytes['read']+=received
            data=decode_member(block,row);value=digest(data);publish(root,row,data);state='downloaded_verified'
        receipt={'name':row['name'],'archive':row['archive'],'dataset_revision':REVISION,'bytes':row['bytes'],'crc32':row['crc32'],'sha256':value,'downloaded_bytes':received,'state':state,'plan_sha256':plan['plan_sha256']}
        (attempt/'files'/(digest(row['name'].encode())+'.json')).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
        return receipt
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(fetch,row):row for row in plan['files']}
        for future in concurrent.futures.as_completed(futures):
            row=futures[future]
            try:results.append(future.result())
            except Exception as e:errors.append({'name':row['name'],'error':repr(e)});stop.set()
    if not errors:
        try:verify_layout(root,plan,complete=True)
        except Exception as e:errors.append({'name':'native_directory_layout','error':repr(e)})
    summary={'status':'VERIFIED' if not errors and len(results)==plan['member_count'] else 'FAILED_PARTIAL_PRESERVED','scope':plan['scope'],
             'completed_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':plan['plan_sha256'],
             'verified_files':len(results),'downloaded_bytes':network_bytes['read'],'verified_member_downloaded_bytes':sum(x['downloaded_bytes'] for x in results),'errors':errors,
             'receipt_directory':str(attempt),'dataset_root':str(root),'prepare_not_run':True,'gpu_seconds':0}
    (attempt/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False))
    if errors:raise RuntimeError('Partial download preserved with immutable member receipts')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scope',choices=list(EXPECTED),required=True)
    group=p.add_mutually_exclusive_group();group.add_argument('--plan',action='store_true');group.add_argument('--download',action='store_true')
    p.add_argument('--approved-sintel-download',action='store_true');p.add_argument('--approval-receipt',type=Path)
    p.add_argument('--workers',type=int,choices=range(1,5),default=4)
    args=p.parse_args();plan=build_plan(args.scope)
    if not args.download:
        if args.approved_sintel_download or args.approval_receipt:p.error('Approval can only be used together with --download')
        RECEIPTS.mkdir(parents=True,exist_ok=True)
        target=RECEIPTS/(args.scope+'.plan.json')
        target.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf8')
        print(json.dumps({k:v for k,v in plan.items() if k not in ('files','archives','layout')}|{'status':'PLAN_ONLY','plan_path':str(target)}));return
    authorization=check_approval(args,plan)
    download(plan,authorization,args.workers)


if __name__=='__main__':main()
