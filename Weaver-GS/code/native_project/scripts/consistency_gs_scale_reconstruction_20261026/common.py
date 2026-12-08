import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = 'consistency_gs_scale_reconstruction_20261026'
RUN = ROOT / 'runs' / NAME
SOURCE = ROOT / 'vendor/gsfixer_20261012/project_v1/Reconstruction'
OLD = ROOT / 'runs/gsfixer_multimode_weight_sweep_20261023'

def utc(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + '.partial.' + str(os.getpid()))
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, p)
def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def pointer(p):
    p = Path(p).resolve()
    return dict(path=str(p), sha256=digest(p), bytes=p.stat().st_size)
def checked(ptr):
    p = Path(ptr['path']); assert p.stat().st_size == ptr['bytes'] and digest(p) == ptr['sha256'], str(p)
    return p
def object_hash(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
def verify_freeze():
    for path, sha in read(RUN/'planning/source_freeze.json')['files'].items():
        assert digest(ROOT/path) == sha, path
    assert digest(RUN/'protocol.json') == read(RUN/'planning/source_freeze.json')['protocol_sha256']
def environment():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TORCH_HOME=str(ROOT/'.cache/torch'), TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')

