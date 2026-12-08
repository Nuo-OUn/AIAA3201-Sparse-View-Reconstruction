"""Download an explicitly approved official room subset with bounded HTTP ranges.

No GPU, no full ZIP, immutable existing files; ZIP CRC and SHA256 receipts.
Requires the prior metadata-only inventory. Invoke only after human approval.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import struct
import urllib.request
import zlib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
DEST = ROOT / 'data/raw/official_validation/mipnerf360'


def select(index):
    ordered = sorted(index['members'], key=lambda x: x['header_offset'])
    selected = []
    for i, row in enumerate(ordered):
        if row['name'].startswith(('room/images_2/', 'room/sparse/0/')):
            if '..' in Path(row['name']).parts or Path(row['name']).is_absolute():
                raise ValueError('Unsafe archive path')
            end = ordered[i+1]['header_offset'] - 1
            overhead = end + 1 - row['header_offset'] - row['compressed_bytes']
            if not 30 <= overhead <= 131072:
                raise ValueError('Unexpected local ZIP overhead')
            selected.append(dict(row, end=end))
    if len(selected) != 314 or sum(x['bytes'] for x in selected) != 336018507:
        raise ValueError('Subset differs from approved inventory')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved-room-download', action='store_true')
    args = parser.parse_args()
    index_path = BASE / 'asset_inventory/mipnerf360_zip_index.json'
    index = json.loads(index_path.read_text())
    rows = select(index)
    if not args.approved_room_download:
        print(json.dumps({'status':'PLAN_ONLY', 'files':len(rows), 'range_bytes':sum(x['end']+1-x['header_offset'] for x in rows), 'uncompressed_bytes':sum(x['bytes'] for x in rows)}))
        return
    receipt_path = BASE / 'asset_inventory/room_download.json'
    if receipt_path.exists():
        raise FileExistsError('Retain previous receipt; verify it instead of replacing it')
    def fetch(row):
        path = DEST / row['name']
        if path.exists():
            data = path.read_bytes()
            received = 0
        else:
            start, end = row['header_offset'], row['end']
            req = urllib.request.Request(index['url'], headers={'Range':f'bytes={start}-{end}', 'If-Match':index['etag']})
            with urllib.request.urlopen(req, timeout=90) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f"bytes {start}-{end}/{index['size']}":
                    raise ValueError('Exact range not honored; refusing full archive')
                block = response.read(end-start+2)
            received = len(block)
            if received != end-start+1:
                raise ValueError('Truncated range')
            header = struct.unpack_from('<4s5H3L2H', block)
            if header[0] != b'PK\x03\x04' or header[2] & 1 or header[3] != row['compression']:
                raise ValueError('Invalid/encrypted/local ZIP mismatch')
            name_len, extra_len = header[-2:]
            name = block[30:30+name_len].decode('utf-8')
            if name != row['name']:
                raise ValueError('Member identity mismatch')
            offset = 30 + name_len + extra_len
            compressed = block[offset:offset+row['compressed_bytes']]
            if len(compressed) != row['compressed_bytes']:
                raise ValueError('Truncated compressed member')
            if row['compression'] == 8:
                decoder = zlib.decompressobj(-15)
                data = decoder.decompress(compressed, row['bytes']+1)
                if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
                    raise ValueError('Invalid deflate stream')
            elif row['compression'] == 0:
                data = compressed
            else:
                raise ValueError('Unsupported compression')
        if len(data) != row['bytes'] or zlib.crc32(data) != row['crc32']:
            raise ValueError('Size/CRC mismatch: '+row['name'])
        digest = hashlib.sha256(data).hexdigest()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as output:
                output.write(data)
        return {'name':row['name'], 'bytes':len(data), 'sha256':digest, 'crc32':row['crc32'], 'downloaded_bytes':received}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(fetch, rows))
    receipt = {'status':'VERIFIED', 'completed_utc':datetime.now(timezone.utc).isoformat(), 'url':index['url'], 'etag':index['etag'],
               'inventory_sha256':hashlib.sha256(index_path.read_bytes()).hexdigest(), 'files':files, 'downloaded_bytes':sum(x['downloaded_bytes'] for x in files),
               'scope':'Official MipNeRF360 ordered room images_2 + sparse model; NOT i3dgs MipNeRF360U room'}
    with receipt_path.open('x') as output:
        json.dump(receipt, output, indent=2)
    print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))


if __name__ == '__main__':
    main()
