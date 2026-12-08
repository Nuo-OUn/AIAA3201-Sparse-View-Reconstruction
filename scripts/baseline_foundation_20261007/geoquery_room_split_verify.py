"""Check recovered ReconFusion indexing against existing room and native parser."""
import ast
import hashlib
import json
from pathlib import Path
import types
import typing
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    splits=OUT/'reconfusion_room_splits'
    transforms=json.loads((splits/'transforms.json').read_text())
    names=[Path(f['file_path']).name for f in transforms['frames']]
    existing=sorted(p.name for p in (ROOT/'data/raw/official_validation/mipnerf360/room/images_2').iterdir() if p.is_file())
    if len(names)!=311 or len(set(names))!=311 or names!=existing:
        raise ValueError('ReconFusion JSON indices do not match native alphabetical room image order')
    source=ROOT/'vendor/geoquery/examples_geoquery/gsplat/datasets/colmap_sparse_depth.py'
    tree=ast.parse(source.read_text())
    parser=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Parser')
    native=next(n for n in parser.body if isinstance(n,ast.FunctionDef) and n.name=='_split_mipnerf360')
    loader=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_load_split_json')
    module=ast.Module(body=[loader,native],type_ignores=[])
    import os
    namespace=dict(np=np,os=os,json=json,Optional=typing.Optional,Dict=typing.Dict,
                   List=typing.List,Tuple=typing.Tuple)
    exec(compile(ast.fix_missing_locations(module),str(source),'exec'),namespace)
    rows=[]
    for count in (3,6,9):
        file=splits/f'train_test_split_{count}.json'
        d=json.loads(file.read_text())
        train,test=d['train_ids'],d['test_ids']
        assert len(train)==count and len(test)==39 and len(set(train))==count and len(set(test))==39
        assert not set(train)&set(test) and min(train+test)>=0 and max(train+test)<311
        assert test==list(range(0,311,8))
        dummy=types.SimpleNamespace(data_dir=str(splits),n_views=count)
        native_train,native_test=namespace['_split_mipnerf360'](dummy,np.arange(311),names)
        assert list(native_train)==train and list(native_test)==test
        rows.append({'n_views':count,'split_sha256':sha(file),
                     'train_names':[names[i] for i in train],'test_names':[names[i] for i in test],
                     'native_split_ast_exact':True,'train_test_names_disjoint':True})
    receipt={'status':'SOURCE_SPLIT_INDEXING_PASS','image_count':len(names),
        'scope':'Exact image filename/order and unmodified native split function only; no native training or photo equivalence.',
        'native_source_sha256':sha(source),'transforms_sha256':sha(splits/'transforms.json'),
        'source_receipt_sha256':sha(OUT/'reconfusion_room_split_receipt_v2.json'),
        'split_checks':rows,'full_ordered_names':names,'gpu_seconds':0,
        'remaining_inputs':['Original images_4 (known80.6MB compressed)',
                            'Precomputed TRAIN-only reference depth in native COLMAP scale',
                            'Native gsplat training dependencies/CPU compilation',
                            'Native initialization/checkpoint provenance and bounded throughput'],
        'official_project_protocols_separate':True,'project_split_modified':False}
    with (OUT/'room_split_verification.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps({'status':receipt['status'],'scene':'room','views':[3,6,9],'heldout':39}))


if __name__=='__main__':main()
