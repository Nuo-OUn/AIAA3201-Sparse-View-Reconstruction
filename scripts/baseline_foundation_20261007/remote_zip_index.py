"""Bounded metadata-only inventory of additional official ZIP references."""
import argparse
import io
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
from datetime import datetime, timezone


def inspect(url):
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'),timeout=30) as response:
        headers = dict(response.headers)
        size = int(response.headers['Content-Length'])
        etag = response.headers.get('ETag')
        modified = response.headers.get('Last-Modified')
    downloaded = 0
    def part(start,end):
        nonlocal downloaded
        h = {'Range':f'bytes={start}-{end}'}
        if etag:
            h['If-Match'] = etag
        elif modified:
            h['If-Unmodified-Since'] = modified
        with urllib.request.urlopen(urllib.request.Request(url,headers=h),timeout=45) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                raise ValueError('Server did not honor exact bounded range')
            b = response.read(end-start+2)
        if len(b) != end-start+1:
            raise ValueError('Truncated range')
        downloaded += len(b)
        if downloaded > 4*1024*1024:
            raise ValueError('Metadata allowance exceeded')
        return b
    tail = part(max(0,size-131072),size-1)
    pos = tail.rfind(b'PK\x05\x06')
    if pos < 0:
        raise ValueError('Missing EOCD')
    fields = struct.unpack_from('<4s4H2LH',tail,pos)
    count,length,offset = fields[4:7]
    if offset == 0xffffffff or length == 0xffffffff or count == 0xffff:
        signature,disk,position,disks = struct.unpack('<4sLQL',tail[pos-20:pos])
        # The authors' 2023 images.zip encodes total disks as 0; the actual
        # Zip64 EOCD below must still confirm a single disk (both indexes 0).
        if signature != b'PK\x06\x07' or disk != 0 or disks not in (0,1):
            raise ValueError('Invalid Zip64 locator')
        fields = struct.unpack('<4sQ2H2L4Q',part(position,position+55))
        if fields[0] != b'PK\x06\x06' or fields[4] != 0 or fields[5] != 0:
            raise ValueError('Multi-disk archive unsupported')
        count,length,offset = fields[-3:]
    if length > 3*1024*1024 or count >= 65535:
        raise ValueError('Metadata count exceeds small-inventory allowance')
    directory = part(offset,offset+length-1)
    z = zipfile.ZipFile(io.BytesIO(directory+struct.pack('<4s4H2LH',b'PK\x05\x06',0,0,count,count,length,0,0)))
    members = [dict(name=x.filename,bytes=x.file_size,compressed_bytes=x.compress_size,header_offset=x.header_offset,crc32=x.CRC,compression=x.compress_type) for x in z.infolist() if not x.is_dir()]
    return dict(url=url,size=size,etag=etag,last_modified=modified,headers=headers,checked_utc=datetime.now(timezone.utc).isoformat(),metadata_bytes=downloaded,members=members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind',choices=['gs_eval','i3dgs_unordered'],required=True)
    args = parser.parse_args()
    urls = {'gs_eval':'https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/evaluation/images.zip',
            'i3dgs_unordered':'https://repo-sam.inria.fr/nerphys/on-the-fly-nvs/datasets/MipNeRF360U.zip'}
    out = Path(__file__).resolve().parents[2]/'runs/baseline_foundation_20261007/asset_inventory'/f'{args.kind}_index.json'
    if out.exists():
        raise FileExistsError(out)
    result = inspect(urls[args.kind])
    with out.open('x') as f:
        json.dump(result,f,indent=2)
    room = [x for x in result['members'] if 'room' in x['name'].split('/')]
    print(json.dumps(dict(kind=args.kind,metadata_bytes=result['metadata_bytes'],room_member_count=len(room),room_compressed_bytes=sum(x['compressed_bytes'] for x in room),room_names=[x['name'] for x in room[:12]])))


if __name__ == '__main__':
    main()
