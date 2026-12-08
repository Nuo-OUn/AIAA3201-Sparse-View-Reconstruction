"""Restore the original lexical template path from its SHA-pinned real path."""
import os
from pathlib import Path
from scale399_qss import checked

def restore(spec,files):
    matches=[p for p in files if p['path'].endswith('/consistency_gs_scale_reconstruction_20261026/run/planning/native_template.json')]
    if len(matches)!=1:raise ValueError('One original native template required')
    source=checked(matches[0])
    alias=Path(spec['project_root'])/'runs/consistency_gs_scale_reconstruction_20261026/planning/native_template.json'
    alias.parent.mkdir(parents=True,exist_ok=True)
    if not alias.exists():
        tmp=alias.with_name(alias.name+'.'+str(os.getpid())+'.tmp')
        tmp.write_bytes(source.read_bytes())
        checked(dict(matches[0],path=str(tmp)))
        os.replace(tmp,alias)
    checked(dict(matches[0],path=str(alias)))
    return dict(matches[0],path=str(alias))
