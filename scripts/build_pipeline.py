"""Generate the reviewable fixed Part 1 stage graph, without submitting any job."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def a(path, field=None, value=None):
    return {'path': path, **({'field': field, 'value': value} if field else {})}


def main():
    cfg = json.loads((ROOT / 'configs/part1.json').read_text())
    stages = []
    env, data = a('logs/environment_ready.json'), a('logs/data_ready.json')
    metric = a('logs/metric_assets_ready.json')
    def stage(name, cmd, outputs, requires=None, depends=None, cpu=False, time='00:15:00', **extra):
        stages.append({'name': name, 'command': ['bash', 'scripts/run_python.sh', *cmd],
                       'outputs': outputs, 'requires': requires or [], 'depends': depends or [],
                       'cpu_only': cpu, 'time': time, 'cpus': 2 if cpu else 4, **extra})
    stage('metric_assets', ['scripts/prepare_assets.py', 'metrics'], [metric], [env], cpu=True)
    stage('omega_assets', ['scripts/prepare_assets.py', 'omega'], [a('weights/vggt_omega/verified.json')],
          [env, a('.cache/huggingface/token')], cpu=True, time='01:00:00', cpus=1)
    stage('reference_re10k', ['-m', 'p4.verify_reference', '--prepared', 'data/prepared/Re10k-1'],
          [a('data/prepared/Re10k-1/reference_verification.json', 'verified', True)], [env, data], cpu=True)
    for method in cfg['initializers']:
        weights = [] if method == 'colmap' else [a(f'weights/{method}/verified.json')]
        smoke = f'runs/diagnostic/DL3DV-2/{method}'
        init_name = 'smoke_init_' + method
        stage(init_name, ['-m', 'p4.initialize', '--method', method, '--scene', 'DL3DV-2', '--diagnostic', '--output', smoke],
              [a(smoke + '/init_complete.json')], [env, data, *weights], cpu=method == 'colmap', prefer_debug=method != 'colmap')
        train_name = 'smoke_gs_' + method
        stage(train_name, ['scripts/smoke_train.py', '--dataset', smoke + '/dataset', '--output', smoke + '/gs',
                          '--seed', str(cfg['seed'])],
              [a(smoke + '/gs/smoke_resume_verified.json', 'status', 'verified')], [env], [init_name], prefer_debug=True)
        eval_name = 'smoke_eval_' + method
        stage(eval_name, ['-m', 'p4.evaluate', '--prepared', 'data/prepared/DL3DV-2', '--dataset', smoke + '/dataset',
                         '--model', smoke + '/gs', '--iteration', '200', '--split', 'validation'],
              [a(smoke + '/gs/evaluation/validation/iteration_200/summary.json')], [metric], [train_name], prefer_debug=True)
        for scene in cfg['scenes']:
            stem = scene.lower().replace('-', '') + '_' + method
            run = f'runs/part1/{scene}/{method}'
            stage('init_' + stem, ['-m', 'p4.initialize', '--method', method, '--scene', scene, '--output', run],
                  [a(run + '/init_complete.json')], [env, data, *weights], [eval_name], cpu=method == 'colmap',
                  time='02:00:00' if method == 'colmap' else '00:30:00', formal=True, cpus=4, mem='64G')
            stage('train_' + stem, ['scripts/train_stage.py', '--dataset', run + '/dataset', '--output', run + '/gs',
                    '--iterations', str(cfg['gs_iterations']), '--seed', str(cfg['seed']), '--checkpoint-iterations',
                    *map(str, cfg['snapshot_iterations']), '--max-seconds', '3300'],
                  [a(run + '/gs/training_status.json', 'status', 'complete')], [env], ['init_' + stem],
                  time='01:00:00', formal=True, max_attempts=2, retry_statuses=['TIMEOUT', 'PREEMPTED', 'NODE_FAIL', 'COMPLETED'], mem='48G')
            # Each snapshot is evaluated independently as soon as it is published.
            # Convergence uses validation; the final model alone uses test RGB.
            for iteration in cfg['snapshot_iterations']:
                split = 'validation'
                reqs = [metric, a(run + f'/gs/point_cloud/iteration_{iteration}/point_cloud.ply'),
                        a(run + f'/gs/point_cloud/iteration_{iteration}/metadata.json')]
                if scene == 'Re10k-1':
                    reqs.append(a('data/prepared/Re10k-1/reference_verification.json', 'verified', True))
                stage(f'eval_{stem}_{iteration}', ['-m', 'p4.evaluate', '--prepared', 'data/prepared/' + scene,
                      '--dataset', run + '/dataset', '--model', run + '/gs', '--iteration', str(iteration), '--split', split],
                      [a(run + f'/gs/evaluation/{split}/iteration_{iteration}/summary.json')], reqs,
                      time='00:08:00', formal=True, mem='24G')
            iteration = cfg['gs_iterations']
            stage(f'test_{stem}', ['-m', 'p4.evaluate', '--prepared', 'data/prepared/' + scene,
                  '--dataset', run + '/dataset', '--model', run + '/gs', '--iteration', str(iteration), '--split', 'test'],
                  [a(run + f'/gs/evaluation/test/iteration_{iteration}/summary.json')], reqs,
                  time='00:08:00', formal=True, mem='24G')
    path = ROOT / 'configs/pipeline.json'
    # Queue-only expiries receive at most two resubmissions, independently of
    # the unchanged runtime retry limits. The controller verifies accounting.
    path.write_text(json.dumps({'version': 1, 'max_total_cny': 10, 'max_queue_retries': 2,
                               'stages': stages}, indent=2) + '\n')
    print(f'Wrote {len(stages)} stages; no jobs submitted')


if __name__ == '__main__':
    main()
