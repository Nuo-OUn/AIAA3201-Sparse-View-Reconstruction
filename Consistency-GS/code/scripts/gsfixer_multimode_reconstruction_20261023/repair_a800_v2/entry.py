"""Execution-only environment repair; keep version verification using real Git."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from ..repair_a800_v1.entry import ROOT, main as render_main

REPAIR=ROOT/'runs/gsfixer_multimode_reconstruction_20261023/repair_a800_v2'

def configure(repair=REPAIR):
    repair=Path(repair);manifest=json.loads((repair/'git_manifest.json').read_text())
    for rel,sha in manifest['files'].items():
        assert hashlib.sha256((repair/rel).read_bytes()).hexdigest()==sha,rel
    os.environ['PATH']=str(repair/'bin')+os.pathsep+os.environ.get('PATH','')
    assert Path(shutil.which('git')).resolve()==(repair/'bin/git').resolve()
    actual=subprocess.check_output(['git','-C',str(ROOT/'vendor/gaussian-splatting'),'rev-parse','HEAD'],text=True).strip()
    assert actual==manifest['vendor_commit'],(actual,manifest['vendor_commit'])
    print(json.dumps({'git_preflight':'PASS','binary':str(repair/'libexec/git'),'commit':actual}),flush=True)
    return actual

def main():
    configure()
    render_main()

if __name__=='__main__':main()
