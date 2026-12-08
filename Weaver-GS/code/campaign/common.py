"""Independent namespace; existing experiments are read-only inputs."""
import hashlib,json,os,subprocess
from pathlib import Path
HOME=Path('/workspace/owner_a')
ROOT=HOME/'project/Project_4'
CODE=Path(__file__).resolve().parent
RUN=HOME/'exp/ConsistencyGS/medium32_w0_w5_a8004_20261031'
PY=ROOT/'envs/gsfixer_20261012/bin/python'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def revision():return subprocess.check_output(['git','-C',str(CODE),'rev-parse','HEAD'],text=True).strip()
def verify():
 freeze=read(os.environ.get('MEDIUM32_FREEZE',str(RUN/'source_freeze.json')))
 assert revision()==freeze['revision'],'Code changed without an audited revision'
 for name,d in freeze['files'].items():assert sha(CODE/name)==d,name
 for name,d in freeze.get('external_files',{}).items():assert sha(name)==d,name
 assert sha(RUN/'protocol.json')==freeze['protocol_sha256']
 return read(RUN/'protocol.json')
