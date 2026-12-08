"""Export the archived implementation/configuration into a NEW working directory.

This never submits jobs, downloads assets, overrides existing files, or declares
the exported workspace ready. Metadata rebinding is a separate explicit action.
"""
import argparse
import hashlib
import json
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--bindings',type=Path,help='JSON token-to-absolute-path mapping; keep outside Git')
    a=p.parse_args();dest=a.output.resolve()
    if dest.exists():raise SystemExit('Output must not exist; refusing to modify an existing experiment.')
    if dest.is_relative_to(RELEASE):raise SystemExit('Use a directory outside the release.')
    bindings={'PROJECT_ROOT':str(dest)}
    if a.bindings:bindings.update(json.loads(a.bindings.read_text(encoding='utf-8')))
    if Path(bindings['PROJECT_ROOT']).resolve()!=dest:raise SystemExit('PROJECT_ROOT must equal --output')
    for key,value in bindings.items():
        if not isinstance(value,str) or not Path(value).is_absolute():raise SystemExit(f'Absolute path needed: {key}')
    def relocate(text):
        for key,value in bindings.items():text=text.replace('${'+key+'}',value.replace('\\','/'))
        return text
    mapping=json.loads((RELEASE/'configs/workspace_file_map.json').read_text(encoding='utf-8'))
    # Use the audited payload, not local import caches produced by CPU tests.
    release_files=json.loads((RELEASE/'provenance/release_manifest.json').read_text(encoding='utf-8'))
    entries={row['path']:row['path'].removeprefix('code/')
             for row in release_files if row['path'].startswith('code/')}
    entries.update(mapping)
    dest.mkdir(parents=True);written=[];unresolved=[]
    for source,target in sorted(entries.items()):
        q=(dest/target).resolve()
        if not q.is_relative_to(dest):raise ValueError(target)
        q.parent.mkdir(parents=True,exist_ok=True)
        text=relocate((RELEASE/source).read_text(encoding='utf-8'))
        q.write_text(text,encoding='utf-8',newline='\n')
        written.append({'path':target,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()})
        if '${' in text:unresolved.append(target)
    record={'status':'EXPORTED_NOT_ASSET_READY','files':written,'unresolved_tokens':unresolved,
            'note':'No input or checkpoint was downloaded or validated. Archived JSON pointer hashes remain historical.'}
    (dest/'export_receipt.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps({'files':len(written),'unresolved_files':len(unresolved),'status':record['status']}))

if __name__=='__main__':main()
