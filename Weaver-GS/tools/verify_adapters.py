"""Verify downloaded model assets without loading a GPU or executing pickle."""
from pathlib import Path
import argparse, hashlib, json
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[1]
for item in json.loads((root/'models/adapters.json').read_text())['assets']:
    f=a.directory/item['name']
    with f.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if f.stat().st_size!=item['bytes'] or digest!=item['sha256']:raise ValueError('Asset mismatch: '+f.name)
    print(f.name+': PASS')
