"""Re-evaluate retained Part 1 snapshots after evaluator repairs, without retraining."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/part1_evaluator_recheck_20261007')
    args = parser.parse_args()
    started = time.perf_counter()
    report = {'status': 'running', 'purpose': 'unchanged retained models; repaired evaluation receipt validation',
              'model_updated': False, 'script_sha256': sha256(Path(__file__)), 'rows': []}
    for scene in ['Waymo-405841', 'DL3DV-2', 'Re10k-1']:
        for method in ['colmap', 'vggt', 'vggt_omega']:
            run = ROOT / 'runs/part1' / scene / method
            old = load_json(run / 'gs/evaluation/test/iteration_30000/summary.json')
            new = evaluate(ROOT / 'data/prepared' / scene, run / 'dataset', run / 'gs',
                           iteration=30000, split='test', output=args.output / scene / method,
                           vendor=ROOT / 'vendor/gaussian-splatting')
            differences = {key: new['metrics'][key] - old['metrics'][key]
                           for key in ['psnr_db', 'ssim', 'lpips_alex']}
            row = {'scene': scene, 'method': method, 'metrics': new['metrics'],
                   'metric_differences': differences, 'all_close': all(abs(v) < 1e-5 for v in differences.values()),
                   'old_inputs': old['inputs'], 'new_inputs': new['inputs']}
            report['rows'].append(row)
            atomic_json(args.output / 'summary.json', report)
            print(scene, method, differences, flush=True)
            gc.collect()
            import torch
            torch.cuda.empty_cache()
    report.update(status='complete', all_close=all(row['all_close'] for row in report['rows']),
                  wall_seconds=time.perf_counter() - started)
    atomic_json(args.output / 'summary.json', report)
    if not report['all_close']:
        raise RuntimeError('Repaired evaluation changed metrics; inspect retained comparisons')


if __name__ == '__main__':
    main()
