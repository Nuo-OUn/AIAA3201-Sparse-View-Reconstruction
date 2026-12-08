"""Read-only correction of caller-label comparison; preserve original evidence."""
from pathlib import Path
from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/remaining_20261009/gs_repeats'


def triggers(events):
    # Official function is training; P1 is train; P3 is train_stage.
    # Preserve the identity of nested clone/split/prune callers.
    return [(e['iteration'], e['method'], '<training_entry>' if e['caller'] in
             {'training', 'train', 'train_stage'} else e['caller']) for e in events]


def selftest():
    a = [{'iteration': 20, 'method': 'densify_and_prune', 'caller': 'training'}]
    b = [{**a[0], 'caller': 'train_stage'}]
    assert triggers(a) == triggers(b)
    assert triggers(a) != triggers([{**b[0], 'iteration': 21}])
    assert triggers(a) != triggers([{**b[0], 'method': 'reset_opacity'}])
    assert triggers(a) != triggers([{**b[0], 'caller': 'densify_and_split'}])
    return 'PASS_CALLER_LABEL_NORMALIZATION_AND_NEGATIVE_CONTROLS'


def main():
    rows = []
    for suite in ('p1', 'p3'):
        paths = {g: OUT / g / f'{suite}_{"continuous" if g == "project" else "native"}/observer/trace.json'
                 for g in ('native_a', 'native_b', 'project')}
        data = {k: read(p) for k, p in paths.items()}
        count = 162 if suite == 'p1' else 160
        for g in ('native_b', 'project'):
            aa, bb = data['native_a']['events'], data[g]['events']
            a = [r for r in data['native_a']['rows'] if r['iteration'] <= count]
            b = [r for r in data[g]['rows'] if r['iteration'] <= count]
            first_loss = next((x['iteration'] for x, y in zip(a, b) if abs(x['loss'] - y['loss']) > 2e-6), None)
            first_count = next((x['iteration'] for x, y in zip(aa, bb) if (x['before'], x['after']) != (y['before'], y['after'])), None)
            rows.append({'suite': suite, 'comparison': g + '_vs_native_a',
                'schedule_trigger_sequence_equal': triggers(aa) == triggers(bb),
                'caller_names': {'native': sorted({e['caller'] for e in aa}), g: sorted({e['caller'] for e in bb})},
                'first_loss_difference_above_original_first_step_tolerance_iteration': first_loss,
                'first_density_count_divergence_iteration': first_count,
                'trace_sha256': {'native_a': sha(paths['native_a']), g: sha(paths[g])}})
    save(OUT / 'schedule_interpretation_v1.json', {'selftest': selftest(), 'source_sha256': sha(__file__),
        'status': 'PASS_SCHEDULE_TRIGGERS' if all(r['schedule_trigger_sequence_equal'] for r in rows) else 'FAIL_SCHEDULE_TRIGGERS',
        'rows': rows, 'original_comparison_sha256': sha(OUT / 'comparison.json'),
        'corrected_diagnostic_issue': 'Original event-key comparison included the Python entry function name. training/train/train_stage are expected distinct labels; timing, called methods and nested caller identity are compared here. Original file retained.',
        'limitations': 'Numeric density-count/loss differences remain real; two native repeats do not establish equivalence margins or statistical equality.'})
    print('GS schedule label interpretation saved')


if __name__ == '__main__': main()
