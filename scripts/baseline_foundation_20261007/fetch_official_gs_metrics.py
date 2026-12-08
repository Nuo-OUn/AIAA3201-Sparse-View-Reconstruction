"""Fetch only the authors' tiny published room metric JSONs (no images/models)."""
import hashlib
import json
from pathlib import Path
import struct
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/baseline_foundation_20261007'
index = json.loads((BASE/'asset_inventory/gs_eval_index.json').read_text())
rows = sorted(index['members'],key=lambda x:x['header_offset'])
out = BASE/'official_reference'
out.mkdir(exist_ok=True)
receipt = []
for i,row in enumerate(rows):
    if row['name'] not in ('room/results.json','room/per_view.json'):
        continue
    start,end = row['header_offset'], rows[i+1]['header_offset']-1
    if end-start+1 > 1024*1024:
        raise ValueError('Tiny JSON metadata allowance exceeded')
    request = urllib.request.Request(index['url'],headers={'Range':f'bytes={start}-{end}','If-Unmodified-Since':index['last_modified']})
    with urllib.request.urlopen(request,timeout=30) as response:
        if response.status != 206 or response.headers['Content-Range'] != f"bytes {start}-{end}/{index['size']}":
            raise ValueError('Range not honored')
        block = response.read(end-start+2)
    if len(block) != end-start+1:
        raise ValueError('Truncated range')
    header = struct.unpack_from('<4s5H3L2H',block)
    offset = 30+header[-2]+header[-1]
    if block[30:30+header[-2]].decode() != row['name']:
        raise ValueError('Member identity mismatch')
    encoded = block[offset:offset+row['compressed_bytes']]
    data = zlib.decompress(encoded,-15) if row['compression']==8 else encoded
    if len(data) != row['bytes'] or zlib.crc32(data) != row['crc32']:
        raise ValueError('CRC/size mismatch')
    target = out/('authors_'+Path(row['name']).name)
    with target.open('xb') as stream:
        stream.write(data)
    receipt.append(dict(name=row['name'],sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),range_bytes=len(block),url=index['url'],last_modified=index['last_modified'],crc32=row['crc32']))
with (out/'authors_metrics_receipt.json').open('x') as stream:
    json.dump(receipt,stream,indent=2)
print((out/'authors_results.json').read_text())
