"""Transport-only fallback: approved exact ranges on local CPU, verified HPC publish.

The original frozen sintel_fetch.py supplies archive validation and safe publication.
No original source, plan, data or receipt is replaced by this helper.
"""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import tarfile
import threading
import time
import urllib.request

import sintel_fetch as frozen

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'runs/baseline_foundation_20261007/neural_official_plan/sintel_transfer_fallback'
STAGING = ROOT / 'data/staging/sintel_transfer_20261008'
DATA = STAGING / 'dataset'
PLAN_PATH = frozen.RECEIPTS / 'full_official_sintel.plan.json'
APPROVAL_PATH = frozen.RECEIPTS / 'authorization.full.20261008.json'
HPC_ROOTS = ('/hpc2ssd/JH_DATA/spooler/hyan904/Project_4', '/hpc2hdd/home/hyan904/project/Project_4')


def utc(): return datetime.now(timezone.utc).isoformat()


def write_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != text:
            raise ValueError('Refusing to replace evidence: ' + str(path))
    else:
        with path.open('x', encoding='utf-8', newline='\n') as stream: stream.write(text)


def load_plan():
    plan = frozen.json_load(PLAN_PATH)
    if plan != frozen.build_plan('full_official_sintel'):
        raise ValueError('Frozen plan differs from independently reconstructed plan')
    auth = frozen.check_approval(argparse.Namespace(approved_sintel_download=False, approval_receipt=APPROVAL_PATH), plan)
    return plan, auth


def local_only():
    if os.name != 'nt' or ROOT.resolve() != Path('E:/Users/AWLCr/Desktop/Project_4').resolve():
        raise ValueError('Local fallback restricted to the authorized mirror')
    if STAGING.is_symlink() or not STAGING.resolve().is_relative_to((ROOT / 'data/staging').resolve()):
        raise ValueError('Unsafe local staging')


def head(plan):
    out = []
    for archive, meta in plan['archives'].items():
        req = urllib.request.Request(meta['url'], method='HEAD', headers={'If-Match':meta['etag']})
        with urllib.request.urlopen(req, timeout=45) as response:
            if response.status != 200 or response.headers.get('ETag') != meta['etag'] or int(response.headers.get('Content-Length', '-1')) != meta['size']:
                raise ValueError('Archive HEAD differs from frozen identity: ' + archive)
            out.append({'archive':archive, 'status':response.status, 'etag':response.headers.get('ETag'), 'size':meta['size']})
    return out


def member(row, plan, attempts):
    destination = frozen.destination(DATA, row['name'])
    receipt = EVIDENCE / 'local_download/files' / (frozen.digest(row['name'].encode()) + '.json')
    if destination.exists():
        old = frozen.json_load(receipt) if receipt.exists() else None
        value = frozen.verify_existing(destination, row, old['sha256'] if old else None)
        if old is None: raise ValueError('Unreceipted existing local file: '+row['name'])
        return old, 0
    failures = []
    for attempt in range(attempts):
        try:
            block = frozen.read_verified_range(plan['archives'][row['archive']], row)
            data = frozen.decode_member(block, row)
            frozen.publish(DATA, row, data)
            result = {'name':row['name'], 'archive':row['archive'], 'dataset_revision':plan['dataset_revision'],
                      'bytes':row['bytes'], 'crc32':row['crc32'], 'sha256':frozen.digest(data),
                      'downloaded_bytes':len(block), 'state':'downloaded_verified', 'plan_sha256':plan['plan_sha256'],
                      'transport':'local_cpu_exact_http_range', 'downloaded_utc':utc(), 'previous_failed_attempts':failures}
            write_new(receipt, result)
            return result, len(block)
        except Exception as exc:
            failures.append({'attempt':attempt+1, 'error':repr(exc)})
            if attempt+1 == attempts: raise RuntimeError(json.dumps({'name':row['name'], 'failures':failures})) from exc
            time.sleep(min(2**attempt, 4))


def local_download(probe=False):
    local_only(); plan, auth = load_plan()
    head_result = head(plan)
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    attempt_dir = EVIDENCE / 'local_download/attempts' / tag
    write_new(EVIDENCE/'local_download/plan.json', plan)
    write_new(EVIDENCE/'local_download/authorization.json', auth)
    frozen.verify_layout(DATA, plan)
    rows = [min((r for r in plan['files'] if r['archive']==a), key=lambda r:r['range_bytes']) for a in plan['archives']] if probe else plan['files']
    started = time.monotonic(); results=[]; errors=[]; received=0
    def task(row): return member(row, plan, attempts=3)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 if probe else 4) as pool:
        futures = {pool.submit(task,row):row for row in rows}
        for f in concurrent.futures.as_completed(futures):
            try:
                result, count = f.result(); results.append(result); received += count
                if len(results)%100 == 0 or probe:
                    print(json.dumps({'completed':len(results), 'planned':len(rows), 'new_bytes':received, 'elapsed_seconds':round(time.monotonic()-started,2)}), flush=True)
            except Exception as exc:
                errors.append({'name':futures[f]['name'], 'error':repr(exc)})
                for pending in futures: pending.cancel()
                break
    if not probe and not errors: frozen.verify_layout(DATA, plan, complete=True)
    summary = {'status':'PROBE_VERIFIED' if probe and not errors else ('VERIFIED' if not errors and len(results)==plan['member_count'] else 'FAILED_PARTIAL_PRESERVED'),
               'scope':plan['scope'], 'completed_utc':utc(), 'plan_sha256':plan['plan_sha256'], 'transport':'local_cpu_exact_http_range',
               'dataset_root':str(DATA), 'verified_files':len(results), 'new_network_bytes':received, 'elapsed_seconds':time.monotonic()-started,
               'head_checks':head_result, 'errors':errors, 'gpu_seconds':0, 'original_download_script_changed':False}
    write_new(attempt_dir/'summary.json', summary)
    if not probe and not errors: write_new(EVIDENCE/'local_download/summary.json', summary)
    print(json.dumps(summary,ensure_ascii=False), flush=True)
    if errors: raise RuntimeError('Download partial files retained')


def pack():
    local_only(); plan, _ = load_plan()
    summary = frozen.json_load(EVIDENCE/'local_download/summary.json')
    if summary['status']!='VERIFIED' or summary['verified_files']!=1648: raise ValueError('Local download incomplete')
    records=[]
    for row in plan['files']:
        receipt = frozen.json_load(EVIDENCE/'local_download/files'/(frozen.digest(row['name'].encode())+'.json'))
        frozen.verify_existing(frozen.destination(DATA,row['name']),row,receipt['sha256']); records.append(receipt)
    frozen.verify_layout(DATA,plan,complete=True)
    target=STAGING/'payload.tar'
    if not target.exists():
        with tarfile.open(target, mode='x') as archive:
            for row in plan['files']:
                archive.add(frozen.destination(DATA,row['name']),arcname=row['name'],recursive=False)
    with target.open('rb') as stream: checksum=hashlib.file_digest(stream,'sha256').hexdigest()
    package = {'status':'VERIFIED_PACKAGE', 'path':str(target), 'bytes':target.stat().st_size,'sha256':checksum,
               'members':len(records), 'plan_sha256':plan['plan_sha256'], 'local_summary_sha256':frozen.digest((EVIDENCE/'local_download/summary.json').read_bytes()),
               'transport':'local_cpu_range_then_hpc_verified','created_utc':utc()}
    write_new(EVIDENCE/'package.json',package); print(json.dumps(package),flush=True)


def receive():
    if os.name!='posix' or str(ROOT.resolve()) not in HPC_ROOTS: raise ValueError('Receive restricted to primary HPC workspace')
    plan, _ = load_plan(); package=frozen.json_load(EVIDENCE/'package.json')
    if package['plan_sha256']!=plan['plan_sha256']: raise ValueError('Transfer package has wrong plan')
    if frozen.digest((EVIDENCE/'local_download/summary.json').read_bytes())!=package['local_summary_sha256']:
        raise ValueError('Local download summary changed after package binding')
    target=STAGING/'payload.tar'
    with target.open('rb') as stream: checksum=hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None
    if checksum is None:
        h=hashlib.sha256()
        with target.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
        checksum=h.hexdigest()
    if target.stat().st_size!=package['bytes'] or checksum!=package['sha256']:raise ValueError('Uploaded payload checksum/size mismatch')
    destination=ROOT/frozen.DEST_REL
    allowed_destinations={Path(base)/frozen.DEST_REL for base in HPC_ROOTS}
    # The established HPC layout links Project_4/data (not Project_4 itself) to
    # the exact SSD project/data directory. Permit only those two fixed targets.
    if destination.is_symlink() or destination.resolve() not in allowed_destinations:
        raise ValueError('Unsafe HPC destination')
    receipts=EVIDENCE/'hpc_verified'; rows={r['name']:r for r in plan['files']}
    local={frozen.json_load(p)['name']:frozen.json_load(p) for p in (EVIDENCE/'local_download/files').glob('*.json')}
    if set(local)!=set(rows):raise ValueError('Local member receipts incomplete or extra')
    frozen.verify_layout(destination,plan)
    started=time.monotonic(); verified=[]
    with tarfile.open(target,'r:') as archive:
        members=archive.getmembers()
        if len(members)!=1648 or len({m.name for m in members})!=1648 or {m.name for m in members}!=set(rows):raise ValueError('Package member set differs')
        for item in members:
            if not item.isfile() or item.size!=rows[item.name]['bytes']:raise ValueError('Unsafe package member')
            stream=archive.extractfile(item)
            data=stream.read(item.size+1)
            row=rows[item.name]; receipt=local[item.name]
            if len(data)!=row['bytes'] or frozen.zlib.crc32(data)!=row['crc32'] or frozen.digest(data)!=receipt['sha256']:raise ValueError('HPC bytes differ from CRC/SHA: '+item.name)
        # All package members have passed size, CRC and SHA before publishing any.
        for item in members:
            row=rows[item.name]; source=local[item.name]
            data=archive.extractfile(item).read(item.size+1)
            frozen.publish(destination,row,data)
            value=frozen.verify_existing(frozen.destination(destination,item.name),row,source['sha256'])
            output=dict(source, transport='local_cpu_range_then_hpc_verified', state='hpc_sha256_crc32_verified',
                        source_local_path=str(PureWindowsPath(package['path']).parent/'dataset'/item.name), hpc_path=str(destination/item.name))
            write_new(receipts/'files'/(frozen.digest(item.name.encode())+'.json'),output);verified.append(output)
    frozen.verify_layout(destination,plan,complete=True)
    write_new(receipts/'plan.json',plan)
    write_new(receipts/'authorization.json',frozen.json_load(APPROVAL_PATH))
    summary={'status':'VERIFIED','scope':plan['scope'],'verified_files':len(verified),'plan_sha256':plan['plan_sha256'],
             'dataset_root':str(destination),'completed_utc':utc(),'transport':'local_cpu_range_then_hpc_verified',
             'local_download_summary':str(EVIDENCE/'local_download/summary.json'),'local_summary_sha256':package['local_summary_sha256'],
             'uploaded_payload_sha256':checksum,'uploaded_payload_bytes':target.stat().st_size,'hpc_crc_sha_verification_seconds':time.monotonic()-started,
             'all_verified_before_publish':True,'atomic_no_overwrite_publish':True,'prepare_not_run':True,'gpu_seconds':0}
    write_new(receipts/'summary.json',summary);print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=['probe','download','pack','receive'])
    args=parser.parse_args()
    if args.mode=='probe':local_download(True)
    elif args.mode=='download':local_download(False)
    elif args.mode=='pack':pack()
    else:receive()


if __name__=='__main__':main()
