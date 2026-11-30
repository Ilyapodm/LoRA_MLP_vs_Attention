"""Independent v2 evaluation: freeze all18 inputs, validate best exports, then explicit test."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

from data import read_manifest
from file_utils import write_json
from study_protocol import read_plan
from study_runtime import environment, queue_lock
from study_queue import validate_admission
from evaluation_protocol import (create_gate, validate_gate, prediction_metrics,
                                 read_evaluation, seal_evaluation)


def load_best(plan, run, directory, labels):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import ViTForImageClassification
    from study_configs import MODEL_ID, CONFIGS, audit_model, targets
    directory = Path(directory)
    base = ViTForImageClassification.from_pretrained(MODEL_ID,
        revision=plan['common']['model_revision'], num_labels=101,
        id2label=dict(enumerate(labels)), label2id={v: k for k, v in enumerate(labels)},
        attn_implementation='sdpa', torch_dtype='float32')
    config, lp = CONFIGS[run['config']], run['config'] == 'LP'
    weights = load_file(str(directory/('head.safetensors' if lp else 'adapter_model.safetensors')), device='cpu')
    prefix = '' if lp else 'base_model.model.'
    expected = {prefix+'classifier.weight': (101, 768), prefix+'classifier.bias': (101,)}
    for name, (rank, nin, nout) in targets(config).items():
        expected[prefix+name+'.lora_A.weight'] = (rank, nin)
        expected[prefix+name+'.lora_B.weight'] = (nout, rank)
    if set(weights) != set(expected) or any(tuple(t.shape) != expected[k] or t.dtype != torch.float32
            or not torch.isfinite(t).all().item() for k, t in weights.items()):
        raise ValueError('Best export contains incorrect or nonfinite tensors')
    if lp:
        base.requires_grad_(False)
        base.classifier.requires_grad_(True)
        base.classifier.load_state_dict({k.removeprefix('classifier.'): v for k, v in weights.items()}, strict=True)
        model = base
    else:
        adapter = json.loads((directory/'adapter_config.json').read_text())
        if (adapter['base_model_name_or_path'] != MODEL_ID or
                adapter['revision'] != plan['common']['model_revision'] or
                adapter['lora_dropout'] != .1 or adapter['bias'] != 'none' or
                adapter['use_rslora'] or adapter['use_dora']):
            raise ValueError('Best adapter recipe differs from the frozen training recipe')
        model = PeftModel.from_pretrained(base, str(directory), is_trainable=True)
    audit_model(model, config)
    state = model.state_dict()
    for key, tensor in weights.items():
        live = key if lp else key.replace('.lora_A.weight', '.lora_A.default.weight').replace('.lora_B.weight', '.lora_B.default.weight')
        if not lp and '.classifier.' in live:
            live = live.replace('.classifier.', '.classifier.modules_to_save.default.')
        if not torch.equal(tensor, state[live]):
            raise ValueError('Loaded model differs from best export: '+live)
    return model.requires_grad_(False).eval()


def infer(model, dataset, entries, profile, *, use_cpu=False):
    """Shared inference loop; CPU injection is for fixtures, never the scientific CLI."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from evaluation_data import collate_evaluation
    if len(dataset) != len(entries) or not entries:
        raise ValueError('Evaluation must cover the complete selected manifest')
    device = 'cpu' if use_cpu else 'cuda'
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=profile['batch_size'], shuffle=False,
                        num_workers=0, drop_last=False, collate_fn=collate_evaluation)
    if not use_cpu:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start, count, loss_sum, predictions = time.perf_counter(), 0, 0.0, []
    with torch.inference_mode():
        for batch in loader:
            labels = batch['labels']
            size = len(labels)
            if (batch['indices'] != list(range(count, count+size)) or
                    labels.tolist() != [e['label'] for e in entries[count:count+size]]):
                raise ValueError('DataLoader reordered/mislabeled evaluation rows')
            pixels = batch['pixel_values'].to(device)
            if not torch.isfinite(pixels).all().item():
                raise ValueError('Nonfinite evaluation pixels')
            context = nullcontext() if use_cpu else torch.autocast('cuda', dtype=torch.float16)
            with context:
                outputs = model(pixel_values=pixels)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs['logits']
            if tuple(logits.shape) != (size, 101) or not torch.isfinite(logits).all().item():
                raise ValueError('Invalid/nonfinite evaluation logits')
            loss = torch.nn.functional.cross_entropy(logits.float(), labels.to(device), reduction='sum')
            if not torch.isfinite(loss).item():
                raise ValueError('Nonfinite evaluation cross entropy')
            loss_sum += loss.item()
            predictions.append(logits.argmax(-1).cpu().numpy())
            count += size
            if count % 3200 == 0:
                print('EVALUATION', count, '/', len(entries), flush=True)
    if not use_cpu:
        torch.cuda.synchronize()
    arrays = {'sample_ids': np.asarray([e['sample_id'] for e in entries]),
              'labels': np.asarray([e['label'] for e in entries], dtype=np.int64),
              'predicted_classes': np.concatenate(predictions).astype(np.int64)}
    metrics, correct = prediction_metrics(arrays['sample_ids'], arrays['labels'], arrays['predicted_classes'], entries)
    arrays['correct'] = correct
    metrics.update(loss=loss_sum/count, inference_seconds=time.perf_counter()-start,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if not use_cpu else None,
                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30 if not use_cpu else None)
    return arrays, metrics


def evaluation_config(gate, run, split, manifest_hash, count):
    training = next(row for row in gate['training_index'] if row['run_id'] == run['run_id'])
    return {'schema_version': 1, 'gate_hash': gate['gate_hash'],
        'evaluation_source_hash': gate['evaluation_source_hash'],
        'training_index_hash': gate['training_index_hash'], 'run': run,
        'training_checksums_sha256': training['training_checksums_sha256'],
        'split': split, 'manifest_hash': manifest_hash, 'sample_count': count,
        'scientific_result': split == 'test', 'environment': gate['environment']}


def evaluate_attempt(model, dataset, entries, profile, output, config, verify_inputs,
                     *, use_cpu=False, expected_validation_count=None, setup_seconds=0):
    import numpy as np
    output = Path(output)
    if use_cpu and config['scientific_result']:
        raise ValueError('CPU fixtures cannot publish scientific test results')
    if len(entries) != config['sample_count']:
        raise ValueError('Evaluation sample count differs from config')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'config.json', config)
    write_json(output/'environment.json', config['environment'])
    write_json(output/'status.json', {'status': 'evaluating', 'split': config['split']})
    try:
        arrays, metrics = infer(model, dataset, entries, profile, use_cpu=use_cpu)
        metrics.update(setup_seconds=setup_seconds,
            expected_training_val_correct_count=expected_validation_count,
            validation_delta_correct=(metrics['correct_count']-expected_validation_count
                                      if expected_validation_count is not None else None))
        np.savez_compressed(output/'predictions.npz', **arrays)
        write_json(output/'metrics.json', metrics)
        verify_inputs()  # Gate, frozen training inputs and manifest must still match after inference.
        (output/'status.json').write_text(json.dumps({'status': 'evaluated', 'split': config['split']})+'\n')
        return seal_evaluation(output, config, entries)
    except BaseException as exc:
        (output/'status.json').write_text(json.dumps({'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
            'split': config['split'], 'reason': type(exc).__name__+': '+str(exc)})+'\n')
        raise


def context(args, current=None):
    plan = read_plan(args.plan, args.protocol)
    gate = json.loads(args.gate.read_text())
    locations = validate_gate(gate, plan, args.final_freeze, args.protocol, args.results, current)
    training_manifest = read_manifest(args.protocol/'data_manifest.json')
    if args.split == 'test':
        from evaluation_data import validate_test_manifest
        manifest = validate_test_manifest(json.loads(args.test_manifest.read_text()), gate, training_manifest)
        entries, manifest_hash = manifest['entries'], manifest['manifest_hash']
    else:
        entries, manifest_hash = training_manifest['val'], training_manifest['content_hash']
    return plan, gate, locations, entries, manifest_hash


def worker(args):
    from transformers import AutoImageProcessor
    from study_configs import MODEL_ID
    from study_train import configure_runtime
    from data import official_train
    from evaluation_data import official_test, EvaluationDataset
    current = environment()
    plan, gate, locations, entries, manifest_hash = context(args, current)
    run = next((r for r in plan['runs'] if r['run_id'] == args.run_id), None)
    if run is None or args.output is None:
        raise ValueError('Worker needs an assigned run and fresh output')
    configure_runtime(gate['profile']['seed'])
    start = time.perf_counter()
    # The only test-loader call occurs after the full gate/context check above.
    source = official_test(gate['dataset_revision']) if args.split == 'test' else official_train(gate['dataset_revision'])
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=gate['model_revision'], use_fast=False)
    dataset = EvaluationDataset(source, entries, processor, gate['label_names'])
    model = load_best(plan, run, locations[run['run_id']]/'best', gate['label_names'])
    config = evaluation_config(gate, run, args.split, manifest_hash, len(entries))
    training_metrics = json.loads((locations[run['run_id']]/'metrics.json').read_text())

    def verify_inputs():
        new_plan, new_gate, _, _, new_hash = context(args, environment())
        if new_gate != gate or new_hash != manifest_hash or new_plan != plan:
            raise ValueError('Evaluation inputs changed during inference')

    result = evaluate_attempt(model, dataset, entries, gate['profile'], args.output, config, verify_inputs,
        expected_validation_count=training_metrics['val_correct_count'] if args.split == 'validation' else None,
        setup_seconds=time.perf_counter()-start)
    print('EVALUATED', run['config'], run['seed'], result['metrics'], flush=True)


def queue(args):
    plan, gate, _, entries, manifest_hash = context(args, environment())
    root = args.output or Path('results/v2/evaluation' if args.split == 'test' else 'results/v2/validation')
    selected = [r for r in plan['runs'] if args.run_id is None or r['run_id'] == args.run_id]
    if not selected:
        raise ValueError('Unknown run ID')
    marker = 'EVALUATED' if args.split == 'test' else 'VALIDATED'
    with queue_lock(root):
        for run in selected:
            attempts = root/run['run_id']/'attempts'
            prior = list(attempts.iterdir()) if attempts.exists() else []
            if any(p.is_symlink() or not p.is_dir() for p in prior):
                raise ValueError('Unsafe evaluation attempt')
            completed = [p for p in prior if (p/marker).exists()]
            config = evaluation_config(gate, run, args.split, manifest_hash, len(entries))
            if len(completed) > 1:
                raise ValueError('Duplicate completed evaluations')
            if completed:
                read_evaluation(completed[0], config, entries)
                print('SKIP verified', run['run_id'], flush=True)
                continue
            if prior and not args.retry_failed:
                raise ValueError('Unresolved evaluation attempt; diagnose before --retry-failed')
            attempts.mkdir(parents=True, exist_ok=True)
            output = attempts/uuid.uuid4().hex
            logs = root/'logs'; logs.mkdir(exist_ok=True)
            command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--worker',
                '--split', args.split, '--run-id', run['run_id'], '--output', str(output.resolve()),
                '--plan', str(args.plan.resolve()), '--protocol', str(args.protocol.resolve()),
                '--final-freeze', str(args.final_freeze.resolve()), '--gate', str(args.gate.resolve()),
                '--test-manifest', str(args.test_manifest.resolve()), '--results',
                *[str(p.resolve()) for p in args.results]]
            print('START', args.split, run['config'], run['seed'], flush=True)
            with (logs/(run['run_id']+'-'+output.name+'.log')).open('x') as log:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
            if code != 0:
                output.mkdir(exist_ok=True)
                if not (output/'status.json').exists():
                    write_json(output/'status.json', {'status': 'failed', 'reason': f'worker setup exit={code}; see {log.name}'})
                raise RuntimeError('Evaluation worker failed: '+str(log.name))
            result = read_evaluation(output, config, entries)
            print('DONE', run['config'], run['seed'], result['metrics']['accuracy'],
                  'validation_delta', result['metrics']['validation_delta_correct'], flush=True)


def collect(args):
    plan, gate, _, entries, manifest_hash = context(args)
    root = args.evaluations
    expected = {r['run_id']: r for r in plan['runs']}
    found = {}
    marker_name = 'EVALUATED' if args.split == 'test' else 'VALIDATED'
    for marker in root.rglob(marker_name):
        config = json.loads((marker.parent/'config.json').read_text())
        identity = config['run']['run_id']
        if identity not in expected or identity in found:
            raise ValueError('Foreign/duplicate test evaluation')
        found[identity] = read_evaluation(marker.parent,
            evaluation_config(gate, expected[identity], args.split, manifest_hash, len(entries)), entries)
    if set(found) != set(expected):
        raise ValueError('Need all18 completed evaluations')
    write_json(args.output, {'schema_version': 1, 'stage': args.split+'-evaluation', 'test_evaluated': args.split == 'test',
        'research_complete': False, 'gate_hash': gate['gate_hash'], 'manifest_hash': manifest_hash,
        'series': plan['common']['series'], 'statistics_spec': plan['common']['statistics'],
        'runs': [found[r['run_id']] for r in plan['runs']]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ('freeze-evaluation', 'prepare-test', 'validate', 'run', 'worker', 'collect'):
        modes.add_argument('--'+mode, action='store_true')
    parser.add_argument('--plan', type=Path, default=Path('final-runs-v2.json'))
    parser.add_argument('--protocol', type=Path, default=Path('artifacts/protocol'))
    parser.add_argument('--final-freeze', type=Path)
    parser.add_argument('--gate', type=Path, default=Path('artifacts/protocol/evaluation-v2.json'))
    parser.add_argument('--test-manifest', type=Path, default=Path('artifacts/protocol/test-manifest-v2.json'))
    parser.add_argument('--results', nargs='+', type=Path, default=[Path('results/v2/final')/x for x in ('rtx4070ti','rtx3090','rtx3060')])
    parser.add_argument('--executor', choices=('rtx3060','rtx4070ti','rtx3090'), default='rtx3060')
    parser.add_argument('--admission', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--evaluations', type=Path)
    parser.add_argument('--run-id')
    parser.add_argument('--split', choices=('test','validation'), default='test')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    args.final_freeze = args.final_freeze or args.protocol/'freeze-v2.json'
    if args.freeze_evaluation:
        if args.gate.exists():
            parser.error('Evaluation freeze exists; preserve it')
        plan = read_plan(args.plan, args.protocol)
        current = environment()
        if args.admission is None:
            receipts = list((Path('results/v2/lr')/args.executor).glob('preflight/*/admission.json'))
            if len(receipts) != 1:
                parser.error('Provide --admission from the evaluation GPU v2 preflight')
            args.admission = receipts[0]
        validate_admission(args.admission, plan, args.executor, current)
        gate = create_gate(plan, args.final_freeze, args.protocol, args.results, args.executor, current)
        args.gate.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.gate, gate)
        print('EVALUATION FREEZE', args.gate.resolve(), gate['gate_hash'])
    elif args.prepare_test:
        from evaluation_data import official_test, prepare_test_manifest
        if args.test_manifest.exists():
            parser.error('Test manifest exists; preserve it')
        plan = read_plan(args.plan, args.protocol)
        gate = json.loads(args.gate.read_text())
        validate_gate(gate, plan, args.final_freeze, args.protocol, args.results, environment())
        train = read_manifest(args.protocol/'data_manifest.json')
        manifest = prepare_test_manifest(official_test(gate['dataset_revision']), gate, train)
        validate_gate(gate, plan, args.final_freeze, args.protocol, args.results, environment())
        args.test_manifest.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.test_manifest, manifest)
        print('TEST MANIFEST', args.test_manifest.resolve(), manifest['manifest_hash'])
        print('CONTENT DIAGNOSTICS', manifest['content_diagnostics'])
    elif args.worker:
        worker(args)
    elif args.collect:
        if args.output is None:
            parser.error('--collect needs --output FILE.json')
        args.evaluations = args.evaluations or Path('results/v2/evaluation' if args.split == 'test' else 'results/v2/validation')
        collect(args)
    else:
        args.split = 'validation' if args.validate else 'test'
        queue(args)


if __name__ == '__main__':
    main()
