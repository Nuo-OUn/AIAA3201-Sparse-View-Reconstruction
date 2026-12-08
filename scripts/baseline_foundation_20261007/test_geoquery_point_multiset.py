"""Duplicate geometry must preserve multiplicity in independent visibility checks."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
from geoquery_native_depth_contract import point_multiset

points=np.array([[1,2,3],[1,2,3],[4,5,6]],np.float32)
colors=np.array([[255,0,0],[255,0,0],[0,255,0]],np.uint8)
expected=point_multiset(points,colors)
assert len(expected)==2 and sum(expected.values())==3
assert point_multiset(points[[2,0,1]],colors[[2,0,1]])==expected
assert point_multiset(points[[0,2]],colors[[0,2]])!=expected
wrong=colors.copy();wrong[1]=[0,0,255]
assert point_multiset(points,wrong)!=expected
out=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native/verification_repair_v2'
out.mkdir(parents=True,exist_ok=True)
with (out/'point_multiset_regression.json').open('x') as f:
    json.dump({'status':'PASS','count':4,'tests':['duplicate multiplicity retained','order invariant','dropped duplicate rejected','wrong color rejected'],'GPU_seconds':0},f,indent=2)
print('PASS:4 independent point/color multiset checks')
