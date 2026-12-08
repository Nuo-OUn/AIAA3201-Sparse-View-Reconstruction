"""Independent known-camera/binary fixtures and source-archive containment."""
import json,math,stat,struct,sys,zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
from geoquery_native_room_parser import independent_cameras,independent_images,independent_points
from geoquery_native_install import extract_source


def main():
    out=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native/cpu_prepare_fixture_v1'
    out.mkdir(exist_ok=False);tests=[]
    (out/'cameras.bin').write_bytes(struct.pack('<QiiQQdddd',1,1,1,8,6,8,10,4,3))
    cameras=independent_cameras(out/'cameras.bin')
    assert np.array_equal(cameras[1]['K'],[[8,0,4],[0,10,3],[0,0,1]])
    tests.append('independent PINHOLE binary intrinsics')
    q=math.sqrt(.5)
    data=struct.pack('<Qidddddddi',1,7,q,0,0,q,1,2,3,1)+b'fixture.JPG\0'+struct.pack('<Q',0)
    (out/'images.bin').write_bytes(data);camera=independent_images(out/'images.bin')['fixture.JPG']
    assert np.allclose(camera['w2c'][:3,:3],[[0,-1,0],[1,0,0],[0,0,1]],rtol=0,atol=1e-14)
    assert np.allclose(camera['c2w'][:3,3],[-2,1,-3],rtol=0,atol=1e-14)
    point=camera['w2c']@np.array([2,1,4,1]);pixel=cameras[1]['K']@point[:3]
    assert np.allclose(pixel[:2]/pixel[2],[4,61/7],rtol=0,atol=1e-14)
    tests += ['known wxyz90degree rotation','translation is not camera center','known independent pixel projection']
    data=struct.pack('<Q',2)+struct.pack('<QdddBBBdQii',42,2,1,4,250,5,6,.2,1,7,0)+struct.pack('<QdddBBBdQ',91,-1,4,6,0,128,255,.1,0)
    (out/'points3D.bin').write_bytes(data);points,colors=independent_points(out/'points3D.bin')
    assert np.array_equal(points,[[2,1,4],[-1,4,6]]) and points.dtype==np.float32
    assert np.array_equal(colors,[[250,5,6],[0,128,255]]) and colors.dtype==np.uint8
    tests += ['sparse point binary record sizes and track skipping','exact point color order and dtype']
    commit='a'*40;prefix='demo-'+commit
    for label,info,body,valid in [
        ('valid',prefix+'/setup.py',b'# fixture',True),
        ('parent_escape',prefix+'/../escape.py',b'data',False),
        ('wrong_commit','demo-wrong/setup.py',b'data',False),
        ('symlink',prefix+'/symlink',b'/outside',False),
    ]:
        archive=out/(label+'.zip')
        with zipfile.ZipFile(archive,'w') as z:
            if label=='symlink':
                entry=zipfile.ZipInfo(info);entry.external_attr=(stat.S_IFLNK|0o777)<<16;z.writestr(entry,body)
            else:z.writestr(info,body)
        try:extract_source(archive,out/(label+'_extracted'),'owner/demo',commit)
        except ValueError:
            if valid:raise
            tests.append('reject source archive '+label)
        else:
            assert valid,label
            assert (out/(label+'_extracted')/'setup.py').read_bytes()==body
            tests.append('extract only exact pinned source prefix')
    result={'status':'PASS','count':len(tests),'tests':tests,'gpu_seconds':0}
    with (out/'receipt.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
