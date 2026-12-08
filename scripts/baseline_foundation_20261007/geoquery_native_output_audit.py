"""CPU-only independent checks of preserved native GeoQuery output.

No project camera conversion, renderer, metric implementation or trainer is used.
PNG PSNR is kept separate from the author's unquantized float metric. Its
consistency interval follows the actual uint8 truncation, not a score threshold.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
GEO = ROOT / 'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def png_psnr_interval(pred, target):
    import numpy as np
    if pred.shape != target.shape or pred.dtype != np.uint8 or target.dtype != np.uint8:
        raise ValueError('Same uint8 RGB geometry required')
    p, t = pred.astype(np.float64) / 255., target.astype(np.float64) / 255.
    # Author code truncates clamp(float_prediction)*255 to uint8. Allow only
    # float32 arithmetic rounding, in addition to that known quantization bin.
    eps = 4 * np.finfo(np.float32).eps
    lo, hi = np.maximum(0., p-eps), np.minimum(1., p+1/255.+eps)
    min_mse = np.square(np.maximum(np.maximum(lo-t, t-hi), 0.)).mean()
    max_mse = np.maximum(np.square(lo-t), np.square(hi-t)).mean()
    mse = np.square(p-t).mean()
    if min(mse, min_mse, max_mse) <= 0:
        raise ValueError('Degenerate perfect-image interval needs separate handling')
    return {'png_psnr_db': float(-10*np.log10(mse)),
            'native_float_psnr_lower_db': float(-10*np.log10(max_mse)),
            'native_float_psnr_upper_db': float(-10*np.log10(min_mse))}


def audit(output='native_short_acceptance_v1', run='native_probe_path_fixed_v2'):
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('A CPU allocation is required')
    import numpy as np
    from PIL import Image
    import torch
    import yaml
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    torch.set_num_threads(2)
    out = GEO/output
    out.mkdir(exist_ok=False)
    src = GEO/run
    criteria = read(GEO/'native_probe_v1/criteria.json')
    native = read(src/'native_result.json')
    if native['status'] != 'NATIVE_FIRST_REFINEMENT_LOOP_PASS_FULL_BENCHMARK_UNVERIFIED':
        raise ValueError('Complete short native run is required')
    if native['criteria_sha256'] != sha(GEO/'native_probe_v1/criteria.json'):
        raise ValueError('Input binding changed')
    for rel, digest in criteria['source_sha256'].items():
        if sha(ROOT/rel) != digest:
            raise ValueError('Author source changed: '+rel)
    commit = subprocess.check_output(['git','-C',str(ROOT/'vendor/geoquery'),'rev-parse','HEAD'], text=True).strip()
    if commit != criteria['official_commit']:
        raise ValueError('Official commit changed')
    subprocess.run(['git','-C',str(ROOT/'vendor/geoquery'),'diff','--exit-code'], check=True, capture_output=True)
    d = src/'native_training'
    cfg = yaml.load((d/'cfg.yml').read_text(), Loader=yaml.BaseLoader)
    expected = {'max_steps':'3100','n_views':'9','data_factor':'4',
                'normalize_world_space':'false','ckpt':'null','lpips_net':'alex',
                'pose_opt':'false','app_opt':'false','use_bilateral_grid':'false',
                'batch_size':'1','init_type':'sfm','low_res_only':'true','window_size':'3'}
    if any(cfg[k] != v for k,v in expected.items()):
        raise ValueError('Unexpected native configuration')
    parsed = read(GEO/'installation_finalize_v2/parser/room_native_parser.json')
    membership = next(x for x in parsed['checks'] if x['train_views'] == 9)
    scene = Path(cfg['data_dir'])/'images_4'
    train_names, test_names = membership['train_names'], membership['test_names']
    if len(train_names)!=9 or len(test_names)!=39 or set(train_names)&set(test_names):
        raise ValueError('Native membership changed')

    def rgb(path):
        with Image.open(path) as im:
            if im.mode != 'RGB' or im.size != (779,519):
                raise ValueError('Unexpected RGB grid: '+str(path))
            return np.asarray(im).copy()

    exact = {f'{i:04d}.png' for i in range(39)}
    paths = [d/'renders/val/3099'/x for x in ('GT','Pred','Alpha')]
    paths += [d/'renders/novel/2999'/x for x in ('Pred','Fixed','Ref','Alpha')]
    if any({p.name for p in q.iterdir()} != exact for q in paths):
        raise ValueError('Missing or extra native images')
    train_hashes = {}
    for name in train_names:
        h = hashlib.sha256(rgb(scene/name).tobytes()).hexdigest()
        train_hashes.setdefault(h, []).append(name)
    rows = []
    for index, name in enumerate(test_names):
        stem = f'{index:04d}.png'
        gt_path, pred_path = (d/'renders/val/3099'/k/stem for k in ('GT','Pred'))
        gt, pred = rgb(gt_path), rgb(pred_path)
        if not np.array_equal(gt, rgb(scene/name)):
            raise ValueError('Independent image pairing/RGB mismatch: '+name)
        ref_path = d/'renders/novel/2999/Ref'/stem
        ref_hash = hashlib.sha256(rgb(ref_path).tobytes()).hexdigest()
        if ref_hash not in train_hashes:
            raise ValueError('Generation reference outside declared TRAIN9')
        fixed_path = d/'renders/novel/2999/Fixed'/stem
        fixed = rgb(fixed_path)
        row = {'index':index, 'test_name':name, 'reference_train_names':train_hashes[ref_hash],
               'gt_sha256':sha(gt_path), 'prediction_sha256':sha(pred_path),
               'generated_sha256':sha(fixed_path), 'reference_sha256':sha(ref_path),
               'generated_rgb_std':float(fixed.std()), **png_psnr_interval(pred,gt)}
        rows.append(row)
    metrics = read(d/'stats/val_step3099.json')
    if not all(math.isfinite(metrics[k]) for k in ('psnr','ssim','lpips')):
        raise ValueError('Nonfinite native evaluation')
    lower = float(np.mean([r['native_float_psnr_lower_db'] for r in rows]))
    upper = float(np.mean([r['native_float_psnr_upper_db'] for r in rows]))
    if not lower-1e-4 <= metrics['psnr'] <= upper+1e-4:
        raise ValueError('Native float PSNR outside independently derived PNG interval')
    state_path = ROOT/native['checkpoint']
    if sha(state_path) != native['checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    if set(state) != {'step','splats'} or state['step'] != 3099:
        raise ValueError('Unexpected native checkpoint structure')
    shapes = {k:list(v.shape) for k,v in state['splats'].items()}
    if not all(torch.isfinite(v).all().item() for v in state['splats'].values()):
        raise ValueError('Nonfinite saved model')
    events = EventAccumulator(str(d/'tb'), size_guidance={'scalars':0}).Reload()
    losses = {tag:[{'step':e.step,'value':e.value} for e in events.Scalars(tag)]
              for tag in ('train/loss','train/l1loss','train/ssimloss','train/num_GS')}
    for tag, values in losses.items():
        if [r['step'] for r in values] != list(range(0,3100,100)) or not all(math.isfinite(r['value']) for r in values):
            raise ValueError('Missing/nonfinite logged scalar: '+tag)
    log = (src/'native_training.log').read_text()
    if 'Warning: No reference depth' in log or 'Adding 39 fixed images to novel dataset...' not in log:
        raise ValueError('Incomplete native refinement')
    times = re.findall(r'Fixing with GeoQuery.*?39/39 \[(\d+):(\d+)<', log)
    if not times:
        raise ValueError('Measured generation elapsed time missing')
    fix_seconds = max(60*int(m)+int(s) for m,s in times)
    report = {'status':'NATIVE_SHORT_OUTPUT_PAIRING_REFERENCE_LOSS_CHECKPOINT_PASS',
              'recorded_utc':datetime.now(timezone.utc).isoformat(),
              'audit_job_id':os.environ['SLURM_JOB_ID'],'native_job_id':native['job_id'],
              'native_result_sha256':sha(src/'native_result.json'),'official_commit':commit,
              'source_sha256':criteria['source_sha256'],'train_names':train_names,'test_names':test_names,
              'frames':rows,'native_float_metrics':metrics,
              'metric_protocol':{'psnr':'torchmetrics data_range1, mean per-frame, float RGB',
                                 'ssim':'torchmetrics default, data_range1, float RGB',
                                 'lpips':'Alex normalize=True, float RGB [0,1]',
                                 'exposure_fit':False,'png_is_not_float_metric':True},
              'independent_png_psnr_mean':float(np.mean([r['png_psnr_db'] for r in rows])),
              'quantization_derived_native_float_psnr_interval':[lower,upper],
              'loss_samples':losses,'saved_tensor_shapes':shapes,
              'loop_iterations':3100,'optimizer_calls_per_parameter_group_source_derived':3100,
              'checkpoint_prior_completed_optimizer_calls':3099,
              'checkpoint_timing':'Native source saves before current optimizer update; inline evaluation follows it.',
              'exact_real_vs_generated_sampling_counts':'NOT_INSTRUMENTED; native stochastic probability0.7/0.3 after first refinement',
              'generation_wall_seconds_rounded':fix_seconds,'generation_count':39,
              'checkpoint_can_resume_full_state':False,
              'missing_recovery_state':['optimizer','scheduler','strategy accumulators','RNG','data loader position','generated loader state'],
              'paper_equivalence':'UNVERIFIED;3100 vs60000,DA3 alternative,no author parent GS checkpoint or room target',
              'claim_limit':'One native room short loop. No claim about complete benchmark or project-depth equivalence.'}
    save(out/'receipt.json', report)
    print(json.dumps({k:report[k] for k in ('status','audit_job_id','native_float_metrics','independent_png_psnr_mean','quantization_derived_native_float_psnr_interval','generation_wall_seconds_rounded')}))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='native_short_acceptance_v1');a=p.parse_args()
    if '/' in a.output or '\\' in a.output or not a.output.startswith('native_short_acceptance_'):
        raise ValueError('Independent acceptance directory required')
    audit(output=a.output)
