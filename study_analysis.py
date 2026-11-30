"""Read-only analysis of all18 sealed test runs and all15 best LoRA adapters."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import platform
import statistics
from types import SimpleNamespace

import numpy as np

from data import canonical_hash
from evaluate import context, evaluation_config
from evaluation_protocol import read_evaluation
from file_utils import file_hash, write_json
from study_configs import CONFIGS, MODEL_ID
from study_results import collect_final_results, inventory
from study_norms import adapter_norms
from study_statistics import exact_mcnemar, holm_adjust, stratified_bootstrap, classification_metrics

ROOT = Path(__file__).resolve().parent
ANALYSIS_SOURCES = ('study_analysis.py', 'study_norms.py', 'study_statistics.py', 'plot_study_analysis.py')


def mean_sd(values):
    return {'mean': statistics.mean(values), 'sample_std': statistics.stdev(values), 'values': values}


def save_csv(path, rows):
    if not rows:
        raise ValueError('Empty result table')
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs(args):
    plan, gate, locations, entries, manifest_hash = context(args)
    expected = {r['run_id']: r for r in plan['runs']}
    found = {}
    paths = {args.plan, args.gate, args.final_freeze, args.test_manifest,
             args.protocol/'data_manifest.json', args.protocol/'model_revision.json',
             args.protocol/'dataset_revision.json'}
    for marker in args.evaluations.rglob('EVALUATED'):
        run = json.loads((marker.parent/'config.json').read_text())['run']
        identity = run['run_id']
        if identity not in expected or identity in found:
            raise ValueError('Foreign/duplicate evaluation')
        found[identity] = read_evaluation(marker.parent,
            evaluation_config(gate, expected[identity], 'test', manifest_hash, len(entries)), entries)
        paths.update(marker.parent/name for name in
                     ('EVALUATED', 'checksums.json', 'config.json', 'environment.json',
                      'status.json', 'metrics.json', 'predictions.npz'))
    if set(found) != set(expected):
        raise ValueError('Need all18 test evaluations')
    for run_id, directory in locations.items():
        paths.update(directory/name for name in inventory(directory, 'final'))
        paths.update(directory/name for name in ('TRAINED', 'training_checksums.json', 'status.json'))
        if next(row for row in gate['training_index'] if row['run_id'] == run_id)['transfer']:
            paths.add(directory.parents[3]/'execution-transfer.json')
    for name in set(plan['source_files']) | set(gate['source_files']) | set(ANALYSIS_SOURCES):
        paths.add(ROOT/name)
    return plan, gate, locations, entries, manifest_hash, found, paths


def snapshot(paths):
    return {str(p.resolve().relative_to(ROOT)): {'sha256': file_hash(p), 'bytes': p.stat().st_size}
            for p in sorted(paths)}


def run_analysis(args):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    plan, gate, locations, entries, manifest_hash, evaluated, input_paths = inputs(args)
    trained = collect_final_results(plan, args.results)['runs']
    seeds = plan['common']['final_seeds']
    names = list(plan['common']['configurations'])
    if len(trained) != 18 or seeds != [42, 43, 44] or len(entries) != 25250:
        raise ValueError('Unexpected experiment dimensions')
    base_path = Path(hf_hub_download(MODEL_ID, 'model.safetensors',
        revision=plan['common']['model_revision'], local_files_only=True,
        cache_dir=ROOT/'cache/huggingface/hub'))
    # Cache weight symlinks resolve to immutable blobs under the project root.
    input_paths.add(base_path)
    before = snapshot(input_paths)
    if args.output.exists():
        raise FileExistsError('Preserve the completed or partial analysis; choose a new --output')
    args.output.mkdir(parents=True)
    labels = np.asarray([e['label'] for e in entries], dtype=np.int64)
    ids = np.asarray([e['sample_id'] for e in entries])
    correct, per_class, confusions, records, norms = {}, [], [], [], []
    norm_rows, norm_groups = [], []
    with safe_open(str(base_path), framework='pt', device='cpu') as base_weights:
        for training in trained:
            task = training['run']
            name, seed, run_id = task['config'], task['seed'], task['run_id']
            test, directory = evaluated[run_id], locations[run_id]
            with np.load(Path(test['path'])/'predictions.npz', allow_pickle=False) as arrays:
                if not np.array_equal(arrays['sample_ids'], ids) or not np.array_equal(arrays['labels'], labels):
                    raise ValueError('Nonpaired test rows')
                metric, confusion = classification_metrics(labels, arrays['predicted_classes'], 101)
                correctness = (arrays['predicted_classes'] == labels)
                if not np.array_equal(correctness, arrays['correct']) or metric['accuracy'] != test['metrics']['accuracy']:
                    raise ValueError('Prediction metrics differ from sealed test result')
                correct[name, seed] = correctness.copy()
            confusions.append(confusion)
            for row in metric.pop('per_class'):
                per_class.append({'config': name, 'seed': seed,
                    'class_name': gate['label_names'][row['class_id']], **row})
            env = json.loads((directory/'environment.json').read_text())
            c, tr, ev = CONFIGS[name], training['metrics'], test['metrics']
            records.append({'run_id': run_id, 'config': name, 'seed': seed, 'lr': task['lr'],
                'r_attn': c.r_attn, 'r_mlp': c.r_mlp,
                'lora_parameters': c.lora_parameters, 'head_parameters': 77669,
                'trainable_parameters': c.trainable_parameters,
                'train_gpu': env['gpu'], 'train_platform': env.get('platform'),
                'test_gpu': gate['environment']['gpu'], 'best_epoch': tr['best_epoch'],
                'validation_accuracy': tr['val_accuracy'], **metric,
                'test_cross_entropy': ev['loss'],
                'error_rate': 1-metric['accuracy'],
                'wall_train_job_seconds': tr['wall_train_job_seconds'],
                'validation_seconds': tr['validation_seconds'], 'checkpoint_seconds': tr['checkpoint_seconds'],
                'train_loop_residual_seconds': tr['train_loop_residual_seconds'],
                'setup_seconds': tr['setup_seconds'], 'export_seconds': tr['export_seconds'],
                'train_peak_allocated_gib': tr['peak_allocated_gib'],
                'train_peak_reserved_gib': tr['peak_reserved_gib'],
                'test_pipeline_seconds': ev['inference_seconds'],
                'test_images_per_second': len(entries)/ev['inference_seconds'],
                'test_peak_allocated_gib': ev['peak_allocated_gib'],
                'test_peak_reserved_gib': ev['peak_reserved_gib'],
                'weight_bytes': sum(p.stat().st_size for p in (directory/'best').glob('*.safetensors')),
                'compact_export_bytes': sum(p.stat().st_size for p in (directory/'best').iterdir() if p.is_file())})
            if name != 'LP':
                value = adapter_norms(directory/'best', name, base_weights, plan['common']['model_revision'])
                norms.append({'run_id': run_id, 'config': name, 'seed': seed, **value})
                norm_rows.extend({'run_id': run_id, 'config': name, 'seed': seed, **row} for row in value['matrices'])
                norm_groups.extend({'run_id': run_id, 'config': name, 'seed': seed, 'group': group, **row}
                    for group, row in {**value['groups'], 'all_active': value['all_active']}.items())
            print('METRICS/NORMS', name, seed, flush=True)
    if len(norms) != 15 or len(norm_rows) != 792:
        raise ValueError('Incomplete LoRA norm collection')
    methods = {}
    for name in names:
        rows = sorted((r for r in records if r['config'] == name), key=lambda r: r['seed'])
        methods[name] = {key: mean_sd([r[key] for r in rows]) for key in
            ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'test_cross_entropy',
             'test_pipeline_seconds', 'test_images_per_second', 'test_peak_allocated_gib')}
        methods[name]['norms'] = {}
        for group in ('attention', 'mlp', 'all_active'):
            rows_g = sorted((r for r in norm_groups if r['config'] == name and r['group'] == group), key=lambda r: r['seed'])
            if rows_g:
                methods[name]['norms'][group] = mean_sd([r['relative_frobenius'] for r in rows_g])
        methods[name]['lora_parameters'] = CONFIGS[name].lora_parameters
        methods[name]['trainable_parameters'] = CONFIGS[name].trainable_parameters
    tests = []
    for hypothesis in plan['common']['statistics']['hypotheses']:
        left, right, seed = (hypothesis[k] for k in ('left', 'right', 'seed'))
        tests.append({**hypothesis, **exact_mcnemar(correct[left, seed], correct[right, seed])})
    if len(tests) != 18:
        raise ValueError('Expected the single predeclared family of18')
    for row, p in zip(tests, holm_adjust([r['p_exact'] for r in tests])):
        row.update(p_holm=p, reject_holm_005=p <= .05)
    pairs = [{'series': series, 'left': left, 'right': right}
             for series, methods_s in plan['common']['series'].items()
             for left, right in combinations(methods_s, 2)]
    differences = np.stack([np.stack([correct[p['left'], seed].astype(float)-correct[p['right'], seed]
                                     for seed in seeds]).mean(axis=0) for p in pairs])
    spec = plan['common']['statistics']['bootstrap']
    print('BOOTSTRAP', spec['replicates'], 'replicates; six shared-index comparisons', flush=True)
    draws = stratified_bootstrap(differences, labels, spec['replicates'], spec['seed'])
    intervals = np.percentile(draws, [2.5, 97.5], axis=0, method='linear')
    paired = []
    for i, pair in enumerate(pairs):
        values = [100*(correct[pair['left'], seed].mean()-correct[pair['right'], seed].mean()) for seed in seeds]
        paired.append({**pair, 'difference_pp': mean_sd(values),
            'bootstrap_percentile95_pp': intervals[:, i].tolist(),
            'holm_significant_seeds': [r['seed'] for r in tests
                if all(r[k] == pair[k] for k in ('series', 'left', 'right')) and r['reject_holm_005']]})
    lp_differences = [{'config': name, 'reference': 'LP', 'difference_pp': mean_sd([
        100*(correct[name, seed].mean()-correct['LP', seed].mean()) for seed in seeds])}
        for name in names if name != 'LP']
    class_summary = []
    for name in names:
        for c in range(101):
            selected = [r for r in per_class if r['config'] == name and r['class_id'] == c]
            class_summary.append({'config': name, 'class_id': c, 'class_name': gate['label_names'][c],
                'recall_mean': statistics.mean(r['recall'] for r in selected),
                'recall_sample_std': statistics.stdev(r['recall'] for r in selected),
                'precision_mean': statistics.mean(r['precision'] for r in selected),
                'f1_mean': statistics.mean(r['f1'] for r in selected)})
    report = {'schema_version': 1, 'stage': 'post-test-analysis',
        'test_evaluated': True, 'planned_numerical_analysis_complete': True,
        'plan_hash': plan['plan_hash'], 'gate_hash': gate['gate_hash'], 'manifest_hash': manifest_hash,
        'statistics_spec': plan['common']['statistics'], 'models': 18,
        'lora_models': 15, 'update_matrices': len(norm_rows),
        'norm_definition': 'deltaW=(alpha/r)*(B@A) in CPU FP32, FP64 squared-norm reductions; '
                           'R=||deltaW||F/||Wbase||F; classifier excluded; '
                           'group R=sqrt(sum delta_sq/sum base_sq) over active targets only',
        'methods': methods, 'paired_comparisons': paired,
        'lp_descriptive_differences': lp_differences, 'mcnemar_holm': tests,
        'runs': records, 'norms': norms,
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
                    'norm_device': 'cpu', 'threads': torch.get_num_threads()},
        'limitations': [
            'Three trained seeds, one backbone/dataset split and a fixed10-epoch budget; no universal causal attribution.',
            'Bootstrap intervals are descriptive, conditional on the three trained seeds; no simultaneous95% coverage.',
            'McNemar is conditional on each trained seed, not a test of expected accuracy across future trainings.',
            'Seed42 trained on RTX4070Ti/Windows; seeds43/44 on RTX3060/Linux; platform and seed are confounded.',
            'Initial classifier hashes differ across participants/platforms; accepted before evaluation.',
            'Time/VRAM comparisons for training require matching hardware/profile; test uses one RTX3060.',
            'Test pipeline timing includes data loading, image transforms, transfers and metric work; not pure GPU latency.',
            'Norm magnitude is descriptive, not causal layer importance. Attention/MLP denominators differ.',
            'Macro-F1/precision/recall and per-class/confusion summaries are additional post-test descriptive metrics.',
            'Balanced test support makes macro recall equal to accuracy and weighted F1 equal to macro F1.',
            'Top5, ECE, AUROC and Brier cannot be reconstructed from saved top1 predictions; logits were not saved.'],
        'sources': {'mcnemar': 'https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html',
                    'holm': 'https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html',
                    'lora': 'https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/lora/layer.py'}}
    write_json(args.output/'analysis.json', report)
    write_json(args.output/'input-index.json', before)
    save_csv(args.output/'run-metrics.csv', records)
    save_csv(args.output/'norm-matrices.csv', norm_rows)
    save_csv(args.output/'norm-groups.csv', norm_groups)
    save_csv(args.output/'mcnemar-holm.csv', tests)
    save_csv(args.output/'per-class-runs.csv', per_class)
    save_csv(args.output/'per-class-summary.csv', class_summary)
    np.savez_compressed(args.output/'confusions.npz', counts=np.stack(confusions),
                        run_ids=np.asarray([r['run_id'] for r in records]))
    np.savez_compressed(args.output/'bootstrap-draws.npz', difference_pp=draws,
                        pairs=np.asarray([p['series']+':'+p['left']+'-'+p['right'] for p in pairs]))
    from plot_study_analysis import write_report, plot_results
    write_report(args.output, report, class_summary)
    if args.plots:
        plot_results(args.output, report)
    # Do not mark completion if any original evidence or analysis code changed.
    context(args)
    if snapshot(input_paths) != before:
        raise ValueError('Input files changed during analysis')
    files = {p.name: {'sha256': file_hash(p), 'bytes': p.stat().st_size}
             for p in sorted(args.output.iterdir()) if p.is_file()}
    seal = {'schema_version': 1, 'stage': 'post-test-analysis', 'gate_hash': gate['gate_hash'],
            'input_index_hash': canonical_hash(before), 'files': files}
    write_json(args.output/'checksums.json', seal)
    write_json(args.output/'ANALYZED', {'checksums_sha256': file_hash(args.output/'checksums.json')})
    print('ANALYZED', args.output.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('final-runs-v2.json'))
    parser.add_argument('--protocol', type=Path, default=Path('artifacts/protocol'))
    parser.add_argument('--gate', type=Path, default=Path('artifacts/protocol/evaluation-v2.json'))
    parser.add_argument('--final-freeze', type=Path, default=Path('artifacts/protocol/freeze-v2.json'))
    parser.add_argument('--test-manifest', type=Path, default=Path('artifacts/protocol/test-manifest-v2.json'))
    parser.add_argument('--results', nargs='+', type=Path,
        default=[Path('results/v2/final')/x for x in ('rtx4070ti', 'rtx3090', 'rtx3060')])
    parser.add_argument('--evaluations', type=Path, default=Path('results/v2/evaluation'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/analysis-v2/final-analysis-v2'))
    parser.add_argument('--plots', action='store_true', help='Requires separately installed matplotlib')
    args = parser.parse_args()
    args.split = 'test'
    run_analysis(args)


if __name__ == '__main__':
    main()
