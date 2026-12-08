"""Fetch only the public ReconFusion ZIP directory and room split JSONs.

No images or model weights. Strict HTTP ranges, CRC checks, 2 MB request cap.
This is source recovery, not permission to adopt a new experiment protocol.
"""
import hashlib
import io
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
URL = 'https://drive.usercontent.google.com/download?id=1y12oIdR2pVCunSJJGMctrI79CFWcYY5v&export=download&confirm=t'
SIZE = 1108213417
CAP = 2000000


def digest(b):
    return hashlib.sha256(b).hexdigest()


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.reserved = json.loads((OUT / 'reconfusion_room_split_receipt.json').read_text())['requested_bytes_including_probe']
        self.requests = []
        self.tail = (OUT / 'reconfusion_zip_tail.bin').read_bytes()
        if len(self.tail) != 65536 or digest(self.tail) != '1d06ce8b7d5433a1e7d1b75e70b03cfa5a3af4155686b275f525df71b4b03c0b':
            raise ValueError('Original tail probe changed')

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        p = offset + (0 if whence == 0 else self.pos if whence == 1 else SIZE)
        if not 0 <= p <= SIZE:
            raise ValueError('Invalid ZIP seek')
        self.pos = p
        return p

    def read(self, n=-1):
        n = SIZE-self.pos if n < 0 else min(n, SIZE-self.pos)
        if not n:
            return b''
        start, end = self.pos, self.pos+n-1
        if start >= SIZE-len(self.tail):
            data = self.tail[start-(SIZE-len(self.tail)):end-(SIZE-len(self.tail))+1]
        else:
            if self.reserved+n > CAP:
                raise ValueError('Small metadata download cap exceeded')
            self.reserved += n
            row = {'start': start, 'end': end, 'reserved_bytes': n}
            self.requests.append(row)
            with urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'}), timeout=30) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
                    raise ValueError('Server did not honor exact requested byte range')
                data = response.read(n+1)
                if len(data) != n:
                    raise ValueError('Partial or excessive range payload')
            row['sha256'] = digest(data)
        self.pos += len(data)
        return data


def main():
    result_path = OUT / 'reconfusion_room_split_receipt_v2.json'
    if result_path.exists():
        raise FileExistsError('Preserve earlier source recovery')
    source = RemoteZip()
    receipt = {'source_page': 'https://reconfusion.github.io/', 'public_zip_url': URL,
               'archive_bytes': SIZE, 'request_cap': CAP, 'gpu_seconds': 0,
               'protocol_adopted': False, 'members': []}
    try:
        with zipfile.ZipFile(source) as z:
            names = z.namelist()
            receipt['archive_entries'] = len(names)
            receipt['metadata_member_names'] = [n for n in names if n.endswith(('.json', '.txt'))]
            for info in z.infolist():
                parts = Path(info.filename).parts
                if 'room' not in parts or Path(info.filename).name not in {'train_test_split_3.json','train_test_split_6.json','train_test_split_9.json','transforms.json'}:
                    continue
                if info.file_size > 1000000 or info.compress_size > 1000000:
                    raise ValueError('Unexpected large split metadata')
                target = OUT / 'reconfusion_room_splits' / Path(info.filename).name
                if target.is_file():
                    data = target.read_bytes()
                    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                        raise ValueError('Retained metadata differs from source directory')
                else:
                    data = z.read(info)  # zipfile checks CRC and compressed size.
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('xb') as stream:
                        stream.write(data)
                parsed = json.loads(data)
                receipt['members'].append({'name': info.filename, 'size': len(data),
                    'sha256': digest(data), 'crc32': info.CRC, 'content': parsed,
                    'path': str(target.relative_to(ROOT))})
        receipt['status'] = 'ROOM_SPLIT_SOURCE_RECOVERED' if receipt['members'] else 'NO_ROOM_JSON_IN_ARCHIVE'
    except Exception as e:
        receipt.update(status='FAILED_NO_AUTO_RETRY', error=repr(e))
        raise
    finally:
        receipt.update(requested_bytes_including_probe=source.reserved, requests=source.requests)
        with result_path.open('x', encoding='utf8') as f:
            json.dump(receipt, f, indent=2)
        print(json.dumps({'status': receipt['status'], 'requested_bytes': source.reserved,
                          'room_jsons': len(receipt['members'])}))


if __name__ == '__main__':
    main()
