"""Small authors-image metric reference; explicitly not training reproduction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
BASE = ROOT/'runs/baseline_foundation_20261007'
OUT = BASE/'official_metric_sample'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    with path.open('x') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)


def prepare():
    OUT.mkdir(exist_ok=False)
    inherited = read(ROOT/'runs/validation_stage01_20261007/stage1_metrics/criteria.json')
    expected = read(BASE/'official_reference/authors_per_view.json')['ours_30000']
    names = sorted(expected['PSNR'])
    chosen = [names[0],names[-1]]
    save(OUT/'criteria.json',dict(names=chosen,scope='Two fixed official room image pairs; metric reproduction only, not full scene mean or training',
         thresholds=inherited['thresholds'],source_sha256=inherited['sources'],
         historical_rule='Paper-version mismatch remains UNVERIFIED if outside the predeclared float/repeat bound; project-vs-native checked separately',
         expected={name:{key:expected[key][name] for key in expected} for name in chosen},normalization='VGG v0.1 official raw RGB [0,1]'))
    index = read(BASE/'asset_inventory/gs_eval_index.json')
    rows = sorted(index['members'],key=lambda x:x['header_offset'])
    wanted = {f'room/test/ours_30000/{folder}/{name}' for folder in ['gt','renders'] for name in chosen}
    selected = [(i,row) for i,row in enumerate(rows) if row['name'] in wanted]
    if len(selected) != 4 or sum(x['compressed_bytes'] for _,x in selected)>10*1024*1024:
        raise ValueError('Only four exact PNGs within 10MiB small-reference allowance')
    receipts = []
    for i,row in selected:
        start,end = row['header_offset'],rows[i+1]['header_offset']-1
        if end-start+1-row['compressed_bytes'] > 131072:
            raise ValueError('Unexpected ZIP overhead')
        request = urllib.request.Request(index['url'],headers={'Range':f'bytes={start}-{end}','If-Unmodified-Since':index['last_modified']})
        with urllib.request.urlopen(request,timeout=60) as response:
            if response.status != 206 or response.headers['Content-Range'] != f"bytes {start}-{end}/{index['size']}":
                raise ValueError('Exact range not honored')
            block=response.read(end-start+2)
        if len(block)!=end-start+1:
            raise ValueError('Truncated range')
        h=struct.unpack_from('<4s5H3L2H',block)
        if block[30:30+h[-2]].decode()!=row['name']:
            raise ValueError('Name mismatch')
        offset=30+h[-2]+h[-1]; compressed=block[offset:offset+row['compressed_bytes']]
        data=zlib.decompress(compressed,-15) if row['compression']==8 else compressed
        if len(data)!=row['bytes'] or zlib.crc32(data)!=row['crc32']:
            raise ValueError('CRC/size mismatch')
        target=OUT/Path(row['name']).parts[-2]/Path(row['name']).name
        target.parent.mkdir(exist_ok=True)
        with target.open('xb') as stream:stream.write(data)
        receipts.append(dict(archive_member=row['name'],path=str(target.relative_to(ROOT)),bytes=len(data),sha256=sha(target),crc32=row['crc32'],downloaded_bytes=len(block)))
    save(OUT/'input_receipts.json',dict(url=index['url'],last_modified=index['last_modified'],criteria_sha256=sha(OUT/'criteria.json'),files=receipts))
    print(json.dumps(dict(status='PREPARED',pairs=2,downloaded_bytes=sum(x['downloaded_bytes'] for x in receipts))))


def gpu():
    from scripts.validation_stage01 import metric_checks as helper
    import lpips
    import numpy as np
    from PIL import Image
    torch=helper.configure_torch()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Requires allocated HPC GPU')
    criteria=read(OUT/'criteria.json'); receipts=read(OUT/'input_receipts.json')
    if sha(OUT/'criteria.json')!=receipts['criteria_sha256'] or helper.source_identity()!=criteria['source_sha256']:
        raise ValueError('Frozen evaluator changed')
    for row in receipts['files']:
        if sha(ROOT/row['path'])!=row['sha256']:
            raise ValueError('Frozen image changed')
    sys.path.insert(0,str(ROOT/'vendor/gaussian-splatting'))
    from lpipsPyTorch.modules.lpips import LPIPS
    image=helper.load_module('authors_reference_image',ROOT/'vendor/gaussian-splatting/utils/image_utils.py')
    loss=helper.load_module('authors_reference_loss',ROOT/'vendor/gaussian-splatting/utils/loss_utils.py')
    from p4.evaluate import psnr_from_mse
    from p4.part2.evaluation import ssim_3dgs
    rows=[]; thresholds=criteria['thresholds']
    with helper.cache_only_loaders(torch,lpips):
        native=LPIPS(net_type='vgg',version='0.1').cuda().eval()
        project=lpips.LPIPS(net='vgg',version='0.1',eval_mode=True,verbose=False).cuda().eval()
        with torch.no_grad():
            for name in criteria['names']:
                arrays=[np.asarray(Image.open(OUT/folder/name).convert('RGB')) for folder in ['renders','gt']]
                if arrays[0].shape!=arrays[1].shape:raise ValueError('No resize/crop allowed')
                x,y=[helper.tensor(a,torch,'cuda').contiguous() for a in arrays]
                n=[float(native(x,y)) for _ in range(2)]; p=[float(project(x,y)) for _ in range(2)]
                repeat=max(abs(n[1]-n[0]),abs(p[1]-p[0]))
                reference=dict(PSNR=float(image.psnr(x,y).mean()),SSIM=float(loss.ssim(x,y)),LPIPS=n[0])
                actual=dict(PSNR=psnr_from_mse(float(((x-y)**2).mean())),SSIM=float(ssim_3dgs(x[0],y[0])),LPIPS=p[0])
                bounds=dict(PSNR=thresholds['psnr_db_absolute'],SSIM=thresholds['ssim_absolute'],LPIPS=thresholds['lpips_absolute_floor']+thresholds['lpips_relative']*abs(n[0])+thresholds['repeat_multiplier']*repeat)
                implementation={key:dict(abs_delta=abs(actual[key]-reference[key]),tolerance=bounds[key],passed=abs(actual[key]-reference[key])<=bounds[key]) for key in bounds}
                historical={key:dict(published=criteria['expected'][name][key],current=reference[key],abs_delta=abs(reference[key]-criteria['expected'][name][key]),within_bound=abs(reference[key]-criteria['expected'][name][key])<=bounds[key]) for key in bounds}
                rows.append(dict(name=name,shape=list(arrays[0].shape),reference=reference,project=actual,implementation=implementation,historical=historical,native_repeats=n,project_repeats=p))
    result=dict(scope=criteria['scope'],status='PASS' if all(v['passed'] for row in rows for v in row['implementation'].values()) else 'FAIL',
                official_saved_sample_reproduction='PASS' if all(v['within_bound'] for row in rows for v in row['historical'].values()) else 'UNVERIFIED',
                training_reproduction='UNVERIFIED',rows=rows,criteria_sha256=sha(OUT/'criteria.json'))
    save(OUT/'results.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=['prepare','gpu'],required=True)
    if parser.parse_args().mode=='prepare':prepare()
    else:gpu()
