"""Import a verified local CPU download while its coordinator holds fetch.lock."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

from co3d_full_assets import ROOT, BASE, RAW, CACHE, materialize
from co3d_parallel_rgb_v3 import approved_cap

allowed = [p.relative_to(ROOT).as_posix()+'/' for p in (BASE, RAW, CACHE)]
ledger_name = (BASE/'network_reservations.jsonl').relative_to(ROOT).as_posix()
archive = Path(sys.argv[1])
cap, amendment_sha = approved_cap(Path(sys.argv[2]))
pending_ledger, files = None, []
with tarfile.open(archive) as tar:
    for member in tar:
        if (not member.isfile() or PurePosixPath(member.name).is_absolute()
            or '..' in PurePosixPath(member.name).parts or not any(member.name.startswith(p) for p in allowed)):
            raise ValueError('Unexpected transfer member: '+member.name)
        payload = tar.extractfile(member).read()
        if member.name == ledger_name:
            old = (ROOT/ledger_name).read_bytes() if (ROOT/ledger_name).exists() else b''
            if not payload.startswith(old):
                raise ValueError('Source network accounting is not append-only')
            rows = [json.loads(line) for line in payload.splitlines()]
            if any(type(row.get('reserved_bytes')) is not int or row['reserved_bytes']<=0 for row in rows):
                raise ValueError('Invalid reservation')
            if sum(row['reserved_bytes'] for row in rows) > cap:
                raise ValueError('Source network budget exceeded')
            pending_ledger = payload
        else:
            materialize(ROOT/member.name, payload)
        files.append({'name': member.name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()})
if pending_ledger is None:
    raise ValueError('Missing network ledger')
temporary = BASE/'network_reservations.transfer.tmp'
with temporary.open('xb') as out:
    out.write(pending_ledger)
temporary.replace(ROOT/ledger_name)
result = {'status': 'EXACT_MEMBERS_IMPORTED', 'files': len(files), 'source_reserved_bytes': sum(json.loads(x)['reserved_bytes'] for x in pending_ledger.splitlines()),
          'complete_inputs': (BASE/'complete.json').exists(), 'raw_root_on_hpc': str(RAW),
          'member_manifest_sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
          'archive': str(archive), 'gpu_seconds': 0, 'network_hard_cap_bytes': cap, 'budget_amendment_sha256': amendment_sha}
receipt = BASE/'local_transfer_imports'/(archive.stem+'.json')
receipt.parent.mkdir(exist_ok=True)
with receipt.open('x') as out:
    json.dump({'summary': result, 'members': files}, out, indent=2)
print(json.dumps(result))
