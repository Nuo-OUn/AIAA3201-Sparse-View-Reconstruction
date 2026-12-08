"""Read-only remaining-source lower bound from existing frozen selections/cache."""
import json
from datetime import datetime, timezone
from pathlib import Path
import co3d_full_assets as source


class CacheOnly:
    def get(self, url, start, end, size, etag, name):
        path = source.CACHE/name
        receipt = path.with_suffix(path.suffix+'.json')
        if not path.is_file() or not receipt.is_file():
            raise FileNotFoundError(name)
        data = path.read_bytes()
        row = source.read(receipt)
        assert row['request'] == dict(url=url,start=start,end=end,size=size,etag=etag)
        assert len(data) == row['bytes'] == end-start+1
        assert source.sha(data) == row['sha256']
        return data


def main():
    selection=source.read(source.BASE/'selection.json')
    links=source.read(source.PRIOR/'sources/co3d_links.json')['full']
    missing={f for row in selection['selected'] for f in row['filenames'] if not (source.RAW/f).is_file()}
    found={}
    unknown_archives=[]
    cache=CacheOnly()
    for category in selection['categories']:
        wanted={n for n in missing if n.startswith(category+'/')}
        if not wanted:continue
        for url in links[category][1:]:
            if not wanted:break
            archive=url.rsplit('/',1)[-1]
            if not (source.BASE/'archive_heads'/(archive+'.json')).is_file():
                unknown_archives.append(archive)
                continue
            try:meta,members=source.archive_index(cache,url)
            except FileNotFoundError:
                unknown_archives.append(archive)
                continue
            for member in members:
                if member.filename not in wanted:continue
                tag=source.sha((url+'|'+member.filename).encode())
                payload=source.CACHE/(tag+'.payload')
                # Fully cached data is reusable. For uncached ZIP members this
                # is a lower bound; local-header extra fields can add bytes.
                lower=0 if payload.is_file() and payload.with_suffix('.payload.json').is_file() else member.compress_size+len(member.filename.encode('utf8'))
                header=source.CACHE/(tag+'.header')
                if not header.is_file():lower+=30
                found[member.filename]={'url':url,'minimum_new_bytes':lower,'compressed_bytes':member.compress_size}
                wanted.remove(member.filename)
    ledger=[json.loads(x) for x in (source.BASE/'network_reservations.jsonl').read_text(encoding='utf8').splitlines()]
    spent=sum(x['reserved_bytes'] for x in ledger)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'READ_ONLY_LOWER_BOUND',
        'selected_frames':selection['frame_count'],'missing_raw_frames':len(missing),
        'located_missing_frames':len(found),'not_located_missing_frames':sorted(missing-set(found)),
        'known_remaining_minimum_bytes':sum(r['minimum_new_bytes'] for r in found.values()),
        'unknown_archives':unknown_archives,'reserved_bytes':spent,'remaining_authorized_bytes':source.CAP-spent,
        'physical_segment_cache_may_reduce_this_bound':False,
        'limitations':'Ignores not-yet-cached archive directories and member local extra fields. Missing raw RGB with cached payload needs CRC/decode materialization, not download.',
        'network_requests':0,'gpu_seconds':0,'frames':found}
    # Large JPEG payloads have not been segmented in these selected images;
    # if that changes, the estimate must deduct existing segment coverage.
    for name,row in found.items():
        if row['compressed_bytes']>2*1024*1024:
            result['physical_segment_cache_may_reduce_this_bound']=True
    out=source.ROOT/'runs/baseline_foundation_20261007/co3d_transfer_tests/remaining_v1.json'
    source.save(out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('frames','not_located_missing_frames','unknown_archives')}))


if __name__=='__main__':main()
