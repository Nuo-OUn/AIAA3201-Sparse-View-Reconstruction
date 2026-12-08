"""Small, allowlisted source/evidence delivery; preserve previous HPC documents."""
import argparse,hashlib,json
from pathlib import Path,PurePosixPath
import tarfile

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'
CLOSURE=BASE/'closure_20261008'
MANIFEST=CLOSURE/'delivery_manifest_native_v4.json'
ARCHIVE=ROOT/'data/staging/baseline_native_delivery_v4.tar'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2)

def build():
    docs=[CLOSURE/'REPORT.zh-CN.md',CLOSURE/'acceptance_table.json',BASE/'acceptance_table.json',
          BASE/'REPORT.zh-CN.md',BASE/'PLAN.zh-CN.md',ROOT/'docs/BASELINE_FOUNDATION.zh-CN.md']
    files=set(docs)
    for directory in (CLOSURE/'native_full_launch_v1',):
        files.update(p for p in directory.rglob('*') if p.is_file())
    files.add(CLOSURE/'geoquery_native/transport_recovery_v1/cleanup_blocked.json')
    files.update(ROOT/'scripts/baseline_foundation_20261007'/p for p in
        ('closeout_native_cpu_and_room.py','record_native_probe_progress_v2.py','sync_native_delivery_v4.py'))
    records=[]
    for p in sorted(files):
        rel=p.relative_to(ROOT).as_posix();old=None
        if p in docs:
            for prefix in ('native_full_launch_v1',):
                original=CLOSURE/prefix/'before_docs'/rel
                if original.exists():old=sha(original);break
            assert old is not None
        records.append({'path':rel,'sha256':sha(p),'bytes':p.stat().st_size,'expected_previous_sha256':old})
    with tarfile.open(ARCHIVE,'x') as t:
        for row in records:t.add(ROOT/row['path'],arcname=row['path'],recursive=False)
    save(MANIFEST,{'files':records,'archive_sha256':sha(ARCHIVE),'archive_bytes':ARCHIVE.stat().st_size})
    print(json.dumps({'files':len(records),'archive_bytes':ARCHIVE.stat().st_size,'manifest':str(MANIFEST)}))

def apply():
    plan=json.loads(MANIFEST.read_text(encoding='utf8'))
    if sha(ARCHIVE)!=plan['archive_sha256']:raise ValueError('Delivery archive changed')
    paths={r['path']:r for r in plan['files']};payload={}
    with tarfile.open(ARCHIVE,'r') as t:
        members=t.getmembers()
        if len(members)!=len(paths) or {m.name for m in members}!=set(paths):raise ValueError('Delivery member mismatch')
        for member in members:
            parts=PurePosixPath(member.name)
            if parts.is_absolute() or '..' in parts.parts or not member.isfile():raise ValueError('Unsafe member')
            row=paths[member.name];data=t.extractfile(member).read()
            if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Delivery content mismatch')
            p=ROOT/member.name
            if p.exists() and sha(p) not in {row['sha256'],row['expected_previous_sha256']}:
                raise ValueError('Existing HPC file differs; preserve it: '+member.name)
            payload[member.name]=data
    backups=[]
    for rel,data in payload.items():
        p=ROOT/rel
        if p.exists() and sha(p)==paths[rel]['sha256']:continue
        if p.exists():
            backup=CLOSURE/'delivery_native_v4_hpc_before'/rel
            backup.parent.mkdir(parents=True,exist_ok=True)
            with backup.open('xb') as f:f.write(p.read_bytes())
            backups.append(rel)
        p.parent.mkdir(parents=True,exist_ok=True)
        temp=p.with_name(p.name+'.native_delivery_v4_new')
        with temp.open('xb') as f:f.write(data)
        temp.replace(p)
    assert all(sha(ROOT/r['path'])==r['sha256'] for r in plan['files'])
    save(CLOSURE/'delivery_verification_native_v4.json',{'status':'PASS','files':len(paths),
        'archived_previous_HPC_documents':backups,'manifest_sha256':sha(MANIFEST)})
    print(json.dumps({'status':'PASS','files':len(paths),'archived_documents':len(backups)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build','apply']);a=p.parse_args()
    {'build':build,'apply':apply}[a.mode]()
