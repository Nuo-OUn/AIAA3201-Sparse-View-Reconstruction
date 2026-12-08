"""Independent RGB identity check across locked train/validation/test filenames.

Read-only evaluator. No split replacement, fitting, training or output overwrite.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import sys
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/content_split'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def save(path,row):
    with path.open('x',encoding='utf8') as f:json.dump(row,f,indent=2,allow_nan=False)


def summarize(rows,key):
    groups=defaultdict(list)
    for r in rows:groups[r[key]].append(r)
    cross=[]
    for digest,items in groups.items():
        splits={r['split'] for r in items}
        if len(splits)>1:
            cross.append({'hash':digest,'frames':[{'name':r['name'],'split':r['split']} for r in items]})
    train={r[key] for r in rows if r['split']=='train'}
    validation={r[key] for r in rows if r['split']=='validation'}
    return {'unique_contents':len(groups),'duplicate_groups':sum(len(v)>1 for v in groups.values()),
            'cross_split_groups':cross,
            'test_content_seen_in_train':[r['name'] for r in rows if r['split']=='test' and r[key] in train],
            'validation_content_seen_in_train':[r['name'] for r in rows if r['split']=='validation' and r[key] in train],
            'test_content_seen_in_validation':[r['name'] for r in rows if r['split']=='test' and r[key] in validation],
            'test_content_unseen_in_train_or_validation':[r['name'] for r in rows if r['split']=='test' and r[key] not in train|validation]}


def main():
    if not os.environ.get('SLURM_JOB_ID'):raise ValueError('Use allocated CPU resources')
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'criteria.json').exists():raise FileExistsError('Preserve prior result')
    save(OUT/'criteria.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(Path(__file__)),
        'criterion':'Exact source bytes, processed bytes and decoded RGB+dimensions SHA256. No perceptual threshold or metric-driven selection.',
        'interpretation':'Distinct filenames do not establish content-disjoint holdout. Overlap identifies dataset/split issues, not training code leakage.',
        'protocol_changes':False,'test_rgb_access':'independent evaluator only, no images or results sent to trainers'})
    summaries=[]
    for scene in ('Re10k-1','DL3DV-2','Waymo-405841'):
        prep=ROOT/'data/prepared'/scene
        m=json.loads((prep/'manifest.json').read_text())
        rows=[]
        for r in m['frames']:
            raw=ROOT/'data/raw'/r['source_path'];processed=prep/r['processed_path']
            source_sha=sha(raw);processed_sha=sha(processed)
            if source_sha!=r['source_sha256'] or processed_sha!=r['processed_sha256']:
                raise ValueError('Frozen input bytes changed: '+r['image_name'])
            with Image.open(processed) as im:
                rgb=im.convert('RGB')
                h=hashlib.sha256(json.dumps(rgb.size).encode()+b'\x00'+rgb.tobytes()).hexdigest()
            rows.append({'name':r['image_name'],'split':r['split'],'source_sha256':source_sha,
                         'processed_sha256':processed_sha,'decoded_rgb_sha256':h})
        checks={key:summarize(rows,key) for key in ('source_sha256','processed_sha256','decoded_rgb_sha256')}
        result={'scene':scene,'manifest_sha256':sha(prep/'manifest.json'),'protocol_hash':m['protocol_hash'],
                'counts':m['counts'],'frames':rows,'identity_checks':checks,'input_bytes_match_frozen_manifest':True}
        save(OUT/(scene+'.json'),result)
        pixel=checks['decoded_rgb_sha256']
        summaries.append({'scene':scene,'counts':m['counts'],'unique_decoded_rgb':pixel['unique_contents'],
                          'test_seen_train_count':len(pixel['test_content_seen_in_train']),
                          'validation_seen_train_count':len(pixel['validation_content_seen_in_train']),
                          'fully_unseen_test_count':len(pixel['test_content_unseen_in_train_or_validation'])})
    save(OUT/'summary.json',{'status':'MEASURED_NO_PROTOCOL_CHANGE','job_id':os.environ['SLURM_JOB_ID'],
        'scenes':summaries,'gpu_seconds':0,'new_method_failure_claim':False})
    print(json.dumps(summaries))


if __name__=='__main__':main()
