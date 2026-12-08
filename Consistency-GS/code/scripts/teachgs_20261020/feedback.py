"""Frozen train-internal teacher plans and reward reduction for TeachGS.

Only TRAIN RGB may be opened here. Historical held-out content hashes serve as
an exclusion list; formal validation/test images or scores never form rewards.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

from scripts.gsfixer_abc_search_20261019.fast_v2.common import ROOT, read, write, digest, pointer, checked, utc

RUN = ROOT / 'runs/teachgs_20261020'
SCENES = ('Re10k-1', 'Waymo-405841')


def choose_teachers(frames, audit, attempted, count=12):
    """Uniform temporal selection after exact content exclusion, before metrics."""
    by_name = {r['name']: r for r in audit}
    blocked = {r['decoded_rgb_sha256'] for r in audit
               if r['split'] != 'train' or r['name'] in attempted}
    good, seen = [], set()
    for row in sorted(frames, key=lambda r:r['original_index']):
        name = row['image_name']; content = by_name[name]['decoded_rgb_sha256']
        assert row['processed_sha256'] == by_name[name]['processed_sha256']
        if row['split'] == 'train' and name not in attempted and content not in blocked | seen:
            good.append(row); seen.add(content)
    if len(good) < count:
        raise ValueError(f'Only {len(good)} unused content-disjoint teacher images; require {count}')
    indices = [round(i*(len(good)-1)/(count-1)) for i in range(count)]
    return [good[i] for i in indices], good


def prepare():
    import numpy as np
    from PIL import Image
    from p4.evaluate import load_verified_reference
    from p4.geometry import Sim3, transform_w2c, invert_pose
    from scripts.gsfixer_reproduction_20261012.adapter.project_input import transform_camera_independent
    from .pixel_feedback import CONTRACT,CONTRACT_SHA
    contract_path=RUN/'planning/pixel_contract.json'
    contract_record={'contract':CONTRACT,'sha256':CONTRACT_SHA,'frozen_before_GPU_gate':True}
    if contract_path.exists():assert read(contract_path)==contract_record
    else:write(contract_path,contract_record)
    rows = []
    for scene in SCENES:
        original = ROOT/'runs/gsfixer_attribution_20261019/inputs'/scene/'manifest.json'
        m = read(original)
        oldplan = read(checked(m['plans']['validation']))
        prepared = Path(oldplan['prepared'])
        source = read(prepared/'manifest.json')
        audit_path = ROOT/'runs/baseline_foundation_20261007/closure_20261008/content_split'/(scene+'.json')
        audit = read(audit_path)
        assert audit['manifest_sha256'] == digest(prepared/'manifest.json')
        spec = read(ROOT/'runs/gsfixer_reproduction_20261012/planning/project_inputs.json')[scene]
        attempted = spec['sparse_input_names']
        selected, available = choose_teachers(source['frames'], audit['frames'], attempted)
        refs, provenance = load_verified_reference(prepared, source)
        assert refs['pixel_coordinates'] == 'integer_pixel_centers'
        references = {r['image_name']:r for r in refs['frames']}
        auditmap = {r['name']:r for r in audit['frames']}
        sim = Sim3(**oldplan['alignment']['estimated_to_reference'])
        assert set(oldplan['alignment']['fit_image_names']).issubset(set(attempted))
        transform = np.asarray(oldplan['normalization']['estimated_world_to_normalized_world'])
        selected_contents={auditmap[r['image_name']]['decoded_rgb_sha256'] for r in selected}
        remaining=[r for r in available if auditmap[r['image_name']]['decoded_rgb_sha256'] not in selected_contents]
        if len(remaining)<49:raise ValueError('Require 49 additional content-disjoint restoration TRAIN frames')
        restoration=[remaining[round(i*(len(remaining)-1)/48)] for i in range(49)]
        targets = []
        for row in selected + restoration:
            name = row['image_name']; ref = references[name]; imagepath = prepared/row['processed_path']
            assert row['split'] == ref['split'] == 'train' and row['processed_path'].startswith('train/images/')
            assert digest(imagepath) == row['processed_sha256']
            with Image.open(imagepath) as im:
                rgb = im.convert('RGB')
                content = hashlib.sha256(json.dumps(rgb.size).encode()+b'\x00'+rgb.tobytes()).hexdigest()
            assert content == auditmap[name]['decoded_rgb_sha256']
            k = np.asarray(ref['K_processed'],dtype=float).copy(); k[0,2] += .5; k[1,2] += .5
            pose = transform_w2c(invert_pose(ref['c2w']), sim.inverse())
            pose = transform_camera_independent(pose, transform)
            targets.append({'image_name':name,'processed_path':row['processed_path'],
                'processed_sha256':row['processed_sha256'],'decoded_rgb_sha256':content,
                'width':row['processed_size'][0],'height':row['processed_size'][1],
                'K_colmap':k.tolist(),'model_w2c':pose.tolist(),'source_split':'train'})
        teacher_targets,restoration_targets=targets[:12],targets[12:]
        plan = {'schema_version':1,'status':'PASS','scene':scene,'split':'teacher',
            'prepared':str(prepared),'targets':teacher_targets,'alignment':oldplan['alignment'],
            'normalization':oldplan['normalization'],'reference':provenance,
            'pose_metrics':None,'available_distinct_teacher_count':len(available),
            'selection':'12 uniform chronological original TRAIN images after exact decoded-content exclusion; no metric selection',
            'excluded_initialization_names':attempted,'excluded_heldout':'All original validation and test decoded contents, not only corrected subset',
            'content_audit':pointer(audit_path),'original_sparse_input_plan':pointer(ROOT/'runs/gsfixer_reproduction_20261012/planning/project_inputs.json'),
            'teacher_rgb_used_for_GS_update':False,'teacher_rgb_used_for_generator_condition':False,
            'teacher_RGB_new_training_information':True,'reference_pose_use':'Teacher reward evaluation only, fixed prior TRAIN-only Sim3; no pose optimization',
            'test_RGB_or_scores_read':False,'formal_validation_scores_read':False}
        folder = RUN/'inputs'/scene; path = folder/'teacher_plan.json'
        if path.exists():
            assert read(path) == plan, 'Never replace a changed teacher protocol'
        else: write(path,plan)
        restoration_plan={**plan,'split':'restoration','targets':restoration_targets,
            'selection':'49 uniform chronological original TRAIN images after excluding Q12 and all O/heldout decoded contents; no metric selection',
            'restoration_rgb_used_for_generator_supervised_training':True,
            'restoration_rgb_used_for_GS_probe_update':False,
            'teacher_names_excluded':[r['image_name'] for r in teacher_targets]}
        rpath=folder/'restoration_plan.json'
        if rpath.exists():assert read(rpath)==restoration_plan
        else:write(rpath,restoration_plan)
        m['plans']['teacher'] = pointer(path)
        m['plans']['restoration'] = pointer(rpath)
        m['teacher_names'] = [r['image_name'] for r in teacher_targets]
        m['restoration_names'] = [r['image_name'] for r in restoration_targets]
        m['teachgs_origin_manifest'] = pointer(original)
        m['teacher_information_policy'] = plan['reference_pose_use']
        dest = folder/'manifest.json'
        if dest.exists(): assert read(dest) == m
        else: write(dest,m)
        rows.append({'scene':scene,'manifest':pointer(dest),'teacher_plan':pointer(path),
                     'restoration_plan':pointer(rpath),'teacher_names':m['teacher_names'],
                     'restoration_names':m['restoration_names'],'available':len(available)})
    result = {'status':'PASS','scenes':rows,'test_access':False,'utc':utc()}
    write(RUN/'planning/feedback_inputs_complete.json',result)
    return result


def pair_weights(reward0, reward1, repeat_spread, temperature=.05):
    assert all(math.isfinite(x) for x in (reward0,reward1,repeat_spread,temperature))
    threshold = max(2*repeat_spread,.01)
    informative = abs(reward0-reward1) > threshold
    if not informative: return [1.,1.],False,threshold
    maximum=max(reward0,reward1); e=[math.exp((v-maximum)/temperature) for v in (reward0,reward1)]
    return [.25+1.5*v/sum(e) for v in e],True,threshold


def legacy_draft_reduce_rewards_NOT_ACTIVE():
    """Historical unexecuted scalar draft; superseded by user's pixel architecture."""
    allrows, conditions = [], []
    for scene in SCENES:
        root=RUN/'experiments/rewards'/scene
        assert read(root/'complete.json')['status']=='COMPLETE'
        def metrics(case):
            row=read(root/case/'evaluation_1000/teacher/summary.json')
            assert row['split']=='teacher' and row['added_updates']==1000
            return row['metrics']
        base=metrics('REAL_ONLY'); initial=read(RUN/'starting'/scene/'teacher/summary.json')['metrics']
        candidates={name:metrics(name) for name in ('c0_s43','c0_s44','c3_s43','c3_s44')}
        repeat=metrics('c0_s43_REPEAT')
        spread=abs(candidates['c0_s43']['psnr_db']-repeat['psnr_db'])
        for clip in (0,3):
            names=[f'c{clip}_s43',f'c{clip}_s44']
            rewards=[candidates[n]['psnr_db']-base['psnr_db'] for n in names]
            weights,informative,threshold=pair_weights(*rewards,spread)
            conditions.append({'scene':scene,'clip_id':clip,'informative':informative,
                'absolute_candidate_PSNR_gap':abs(rewards[0]-rewards[1]),'repeat_spread_db':spread,
                'threshold_db':threshold,'weights':weights,'sum_weights':sum(weights)})
            for name,reward,weight in zip(names,rewards,weights):
                metric=candidates[name]
                allrows.append({'id':scene+'__'+name,'scene':scene,'case':name,'clip_id':clip,
                    'seed':int(name.split('_s')[1]),'reward':reward,'weight':weight,'informative':informative,
                    'teacher_metrics':metric,'real_only_teacher_metrics':base,'parent_teacher_metrics':initial,
                    'delta_vs_real_only':{k:metric[k]-base[k] for k in ('psnr_db','ssim','lpips_alex')},
                    'delta_vs_parent':{k:metric[k]-initial[k] for k in ('psnr_db','ssim','lpips_alex')},
                    'source':pointer(root/name/'evaluation_1000/teacher/summary.json')})
    informative=sum(c['informative'] for c in conditions)
    result={'status':'PASS','scientific_gate':'PASS' if informative else 'NO_RELIABLE_REWARD',
        'proceed':bool(informative),'informative_pairs':informative,'candidates':allrows,'conditions':conditions,
        'reward_definition':'mean teacher PSNR(candidate after 1000 updates) minus matched REAL_ONLY after 1000 updates',
        'weight_definition':'.25 + 1.5 * softmax(pair reward / .05); noninformative pair exactly [1,1]',
        'reliability_gate':'abs pair PSNR difference > max(2*samecandidate numerical repeat spread,0.01 dB)',
        'formal_validation_or_test_used':False,'single_sampling_seed':0,'utc':utc()}
    write(RUN/'planning/teacher_rewards.json',result)
    return result


def reduce_pixel_preferences():
    """DPO pairs use the same one-step Q loss as pixel credit, never GS scores."""
    index_path=RUN/'planning/pixel_reward_cases.json';index=read(index_path)
    entries=index['cases'];repeats=index['repeats'];byid={r['id']:r for r in entries}
    assert len(byid)==len(entries)
    receipts={r['id']:read(r['receipt']) for r in entries}
    noise={}
    for repeated in repeats:
        original=receipts[repeated['id']];second=read(repeated['receipt'])
        assert original['status']==second['status']=='PASS'
        assert original['identity']==second['identity'] and original['video_sha256']==second['video_sha256']
        key=(byid[repeated['id']]['scene'],str(byid[repeated['id']]['condition_id']))
        # Include both reward and actual Q variation, since real-only baseline
        # is itself evaluated through a first-order rasterizer calculation.
        spread=max(abs(original['teacher_reward']-second['teacher_reward']),
                   abs(original['q_plus']-second['q_plus']),
                   abs(original['q_real_only']-second['q_real_only']))
        noise[key]=max(noise.get(key,0.),spread)
    groups={}
    for row in entries:
        receipt=receipts[row['id']]
        assert receipt['status']=='PASS' and receipt['mode']=='reward'
        assert not receipt['test_access']
        groups.setdefault((row['scene'],str(row['condition_id'])),[]).append(row)
    pairs=[];excluded=[]
    for key,rows in sorted(groups.items()):
        assert len(rows)==2 and {r['seed'] for r in rows}=={43,44}
        if key not in noise:raise ValueError('Require same-candidate repeat per DPO condition: '+str(key))
        left,right=rows;a,b=receipts[left['id']],receipts[right['id']]
        assert a['identity']==b['identity']
        gap=abs(a['teacher_reward']-b['teacher_reward']);threshold=max(8*noise[key],1e-7)
        informative=gap>threshold
        if a['teacher_reward']>=b['teacher_reward']:winner,loser=left,right
        else:winner,loser=right,left
        evidence={'scene':key[0],'condition_id':key[1],'status':'PASS' if informative else 'DO_NOT_PROCEED',
            'reward_separable':informative,'reward_source':'training_internal_feedback',
            'validation_access':False,'test_access':False,'reward_gap':gap,'repeat_noise':noise[key],
            'minimum_separation':threshold,'separation_rule':'abs gap > max(8*samecandidate repeatnoise,1e-7) Q MSE units',
            'winner':winner,'loser':loser,'winner_reward':receipts[winner['id']]['teacher_reward'],
            'loser_reward':receipts[loser['id']]['teacher_reward'],'probe_identity':a['identity'],
            'winner_receipt':pointer(winner['receipt']),'loser_receipt':pointer(loser['receipt'])}
        (pairs if informative else excluded).append(evidence)
    result={'status':'PASS','DPO_scientific_gate':'PASS' if pairs else 'DO_NOT_PROCEED',
        'DPO_proceed':bool(pairs),'pixel_C_gate_is_independent':True,'pairs':pairs,'nonseparable_pairs':excluded,
        'index':pointer(index_path),'reward_source':'training_internal_feedback','validation_access':False,
        'test_access':False,'utc':utc()}
    write(RUN/'planning/pixel_preferences.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','pixel-reduce']);a=p.parse_args()
    print(json.dumps(prepare() if a.action=='prepare' else reduce_pixel_preferences()))

if __name__=='__main__': main()
