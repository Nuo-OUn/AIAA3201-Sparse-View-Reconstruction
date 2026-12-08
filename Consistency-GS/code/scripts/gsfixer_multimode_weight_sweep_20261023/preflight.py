"""Allocated CPU validation of old inputs and the four frozen coefficients."""
import subprocess
import sys
from collections import Counter
from .common import *

def main():
    import torch
    assert read(RUN/'release.json')['previous_verified_complete']
    protocol=read(RUN/'protocol.json');assert protocol['weights']==WEIGHTS
    schedule=read(RUN/'planning/schedule.json');assets=read(RUN/'planning/assets.json')
    assert len(schedule)==320 and digest(RUN/'planning/schedule.json')==digest(OLD/'planning/schedule.json')
    assert [r['update'] for r in schedule]==list(range(1,321))
    counts=Counter((r['pair'],r['augmentation']) for r in schedule)
    assert len(counts)==32 and set(counts.values())=={10}
    files={};num=0
    for pair in assets['train_pairs']+assets['validation_pairs']:
        plan=read(RUN/'planning/pairs'/f'{pair}.json')
        assert plan['role']==('train' if pair in assets['train_pairs'] else 'validation')
        from .contracts import common_indices
        for mode in ('normal','reverse','nonuniform'):
            path=folder(pair,mode)/'complete.json';rec=read(path);assert rec['status']=='PASS'
            for key in ('condition','clean'):
                if rec.get(key) is not None:
                    p=checked(rec[key]);files[str(p)]=rec[key]['sha256']
            assert rec['role']==plan['role']
            ids=[f['camera_id'] for f in plan['modes'][mode]]
            common_indices([f['camera_id'] for f in plan['modes']['normal']],ids)
            for frame in plan['modes'][mode]:
                assert frame['source_split']=='train' and 'real photograph' in frame['gt_kind']
                p=Path(frame['rgb']['path'])
                if str(p) not in files:checked(frame['rgb']);files[str(p)]=frame['rgb']['sha256']
            num+=1
    assert set(TRAIN).isdisjoint(VALIDATION)
    # Use the exact inherited independent GS validation plan, never the repair GT pool.
    assert digest(RUN/'planning/scenes.json')==digest(PREVIOUS_GS/'planning/scenes.json')
    for scene,v in read(RUN/'planning/scenes.json').items():
        checked(v['parent']);checked(v['ply'])
        assert v['validation']['split']=='validation'
        for target in v['validation']['targets']:checked(target['rgb'])
    p=subprocess.run([sys.executable,'-B','-m','unittest','scripts.gsfixer_multimode_weight_sweep_20261023.test_contracts','-v'],cwd=ROOT,capture_output=True,text=True)
    (RUN/'planning/hpc_tests.log').write_text(p.stdout+p.stderr);assert p.returncode==0,p.stderr
    write(RUN/'preflight.json',dict(status='PASS',utc=utc(),coefficients=WEIGHTS,condition_groups=num,
        hashed_assets=files,original_schedule_unchanged=True,training_and_validation_scenes_disjoint=True,
        actual_gpu_gates='pending per-arm integrated checks; CPU validation is not a GPU pass'))

if __name__=='__main__':main()
