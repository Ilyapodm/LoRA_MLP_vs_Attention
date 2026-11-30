"""Independent evaluation release, all18 training gate and sealed prediction artifacts."""
import json
from pathlib import Path
import re

from data import canonical_hash, read_manifest
from file_utils import file_hash, write_json
from study_protocol import make_freeze, validate_freeze, seal_hash
from study_results import collect_final_results, inventory
from study_runtime import GPU_PATTERNS
from study_transfer import validate_transfer, provenance

ROOT = Path(__file__).resolve().parent
SOURCE_FILES = ('evaluation_protocol.py', 'evaluation_data.py', 'evaluate.py', 'study_transfer.py')


def evaluation_sources():
    return {name: file_hash(ROOT/name) for name in SOURCE_FILES}


def evaluation_profile(plan):
    return {'weights': 'float32', 'autocast': 'float16', 'device': 'cuda',
            'attention': 'sdpa', 'tf32': False, 'batch_size': plan['common']['profile']['eval_batch'],
            'workers': 0, 'seed': 2026, 'transform': plan['common']['transform_version'],
            'test_split': 'validation', 'test_samples': 25250, 'class_count': 101,
            'samples_per_class': 250, 'order': 'official-row-index-ascending',
            'predictions': ['sample_ids', 'labels', 'predicted_classes', 'correct'],
            'save_logits': False, 'augmentation': False}


def training_index(plan, roots):
    collected = collect_final_results(plan, roots)
    rows, locations, ordinary, transferred = [], {}, {}, []
    for result in collected['runs']:
        run, path = result['run'], Path(result['path'])
        env = json.loads((path/'environment.json').read_text())
        if 'execution_transfer' in env:
            root = path.parents[3]
            record_path = root/'execution-transfer.json'
            record = json.loads(record_path.read_text())
            validate_transfer(record, plan, run['executor'],
                              record['destination_admission_sha256'])
            if env['execution_transfer'] != provenance(record) or run['run_id'] not in record['run_ids']:
                raise ValueError('Result has invalid execution-transfer provenance')
            actual = record['actual_executor']
            raw_env = {k: v for k, v in env.items() if k != 'execution_transfer'}
            transferred.append((actual, raw_env))
            transfer = {'sha256': file_hash(record_path), 'record': record}
        else:
            actual, raw_env, transfer = run['executor'], env, None
            if actual in ordinary and ordinary[actual] != raw_env:
                raise ValueError('Training environment differs within an executor')
            ordinary[actual] = raw_env
        if not re.search(GPU_PATTERNS[actual], raw_env.get('gpu', ''), re.I):
            raise ValueError('Recorded training GPU differs from actual executor')
        rows.append({'run_id': run['run_id'], 'run': run,
            'training_checksums_sha256': result['checksums_sha256'],
            'trained_marker_sha256': file_hash(path/'TRAINED'),
            'progress_status_sha256': file_hash(path/'status.json'),
            'files': inventory(path, 'final'), 'actual_executor': actual, 'transfer': transfer})
        locations[run['run_id']] = path
    for actual, env in transferred:
        if ordinary.get(actual) != env:
            raise ValueError('Transferred environment differs from destination training block')
    return rows, locations


def create_gate(plan, freeze_path, protocol, roots, executor, environment):
    validate_freeze(freeze_path, plan)
    if plan['stage'] != 'final':
        raise ValueError('Evaluation requires the final plan')
    index, _ = training_index(plan, roots)
    if not re.search(GPU_PATTERNS[executor], environment.get('gpu', ''), re.I):
        raise ValueError('Evaluation executor differs from GPU')
    manifest = read_manifest(Path(protocol)/'data_manifest.json')
    if manifest['content_hash'] != plan['common']['manifest_hash']:
        raise ValueError('Training manifest differs from final plan')
    sources = evaluation_sources()
    return seal_hash({'schema_version': 1, 'stage': 'evaluation-freeze',
        'plan_hash': plan['plan_hash'], 'final_freeze_hash': make_freeze(plan)['freeze_hash'],
        'training_source_hash': plan['common']['source_hash'],
        'training_index': index, 'training_index_hash': canonical_hash(index),
        'source_files': sources, 'evaluation_source_hash': canonical_hash(sources),
        'profile': evaluation_profile(plan), 'executor': executor, 'environment': environment,
        'label_names': manifest['label_names'], 'model_revision': plan['common']['model_revision'],
        'dataset_revision': plan['common']['dataset_revision'],
        'selection_uses_test': False}, 'gate_hash')


def validate_gate(gate, plan, freeze_path, protocol, roots, current=None):
    expected = create_gate(plan, freeze_path, protocol, roots, gate['executor'], gate['environment'])
    if gate != expected:
        raise ValueError('Evaluation gate differs from sources, freeze or all18 trained artifacts')
    if current is not None and current != gate['environment']:
        raise ValueError('Evaluation environment changed since evaluation freeze')
    return training_index(plan, roots)[1]


def prediction_metrics(sample_ids, labels, predicted, expected):
    import numpy as np
    ids, labels, predicted = np.asarray(sample_ids), np.asarray(labels), np.asarray(predicted)
    count = len(expected)
    if (ids.dtype.kind != 'U' or labels.dtype.kind not in 'iu' or predicted.dtype.kind not in 'iu'
            or ids.shape != (count,) or labels.shape != (count,) or predicted.shape != (count,)):
        raise ValueError('Invalid prediction shapes or dtypes')
    expected_ids = np.asarray([e['sample_id'] for e in expected])
    expected_labels = np.asarray([e['label'] for e in expected])
    if (len(set(ids.tolist())) != count or not np.array_equal(ids, expected_ids)
            or not np.array_equal(labels, expected_labels) or np.any(predicted < 0) or np.any(predicted >= 101)):
        raise ValueError('Prediction IDs/order/labels/classes differ from manifest')
    correct = labels == predicted
    return {'correct_count': int(correct.sum()), 'sample_count': count,
            'accuracy': float(correct.mean())}, correct


def artifact_inventory(path):
    path = Path(path)
    names = ('config.json', 'environment.json', 'metrics.json', 'predictions.npz', 'status.json')
    files = [path/name for name in names]
    if path.is_symlink() or any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Missing/unsafe evaluation artifact')
    return {p.name: {'sha256': file_hash(p), 'bytes': p.stat().st_size} for p in files}


def read_evaluation(path, expected_config, entries):
    import numpy as np
    path = Path(path)
    if (expected_config['sample_count'] != len(entries) or not entries or
            expected_config['scientific_result'] != (expected_config['split'] == 'test')):
        raise ValueError('Evaluation split/count/scientific status is inconsistent')
    marker = path/('EVALUATED' if expected_config['split'] == 'test' else 'VALIDATED')
    sums = path/'checksums.json'
    if marker.is_symlink() or sums.is_symlink():
        raise ValueError('Unsafe evaluation completion marker')
    if json.loads(marker.read_text()) != {'checksums_sha256': file_hash(sums)}:
        raise ValueError('Evaluation completion hash mismatch')
    if json.loads(sums.read_text()) != artifact_inventory(path):
        raise ValueError('Evaluation artifact checksum mismatch')
    if json.loads((path/'config.json').read_text()) != expected_config:
        raise ValueError('Evaluation belongs to another model/gate/manifest')
    if json.loads((path/'environment.json').read_text()) != expected_config['environment']:
        raise ValueError('Evaluation environment differs from the frozen environment')
    if json.loads((path/'status.json').read_text()) != {'status': 'evaluated', 'split': expected_config['split']}:
        raise ValueError('Evaluation did not complete')
    with np.load(path/'predictions.npz', allow_pickle=False) as data:
        if set(data.files) != {'sample_ids', 'labels', 'predicted_classes', 'correct'}:
            raise ValueError('Unexpected predictions inventory')
        metrics, correct = prediction_metrics(data['sample_ids'], data['labels'], data['predicted_classes'], entries)
        if data['correct'].dtype != np.bool_ or not np.array_equal(data['correct'], correct):
            raise ValueError('Incorrect saved correctness vector')
    saved = json.loads((path/'metrics.json').read_text())
    if any(saved.get(k) != v for k, v in metrics.items()):
        raise ValueError('Evaluation metrics differ from predictions')
    canonical_hash(saved)  # Reject NaN/Infinity in diagnostic fields too.
    return {'path': str(path), 'config': expected_config, 'metrics': saved,
            'checksums_sha256': file_hash(sums)}


def seal_evaluation(path, config, entries):
    path = Path(path)
    marker = 'EVALUATED' if config['split'] == 'test' else 'VALIDATED'
    if any((path/n).exists() for n in ('checksums.json', 'EVALUATED', 'VALIDATED')):
        raise FileExistsError('Completed evaluation cannot be replaced')
    write_json(path/'checksums.json', artifact_inventory(path))
    write_json(path/marker, {'checksums_sha256': file_hash(path/'checksums.json')})
    try:
        return read_evaluation(path, config, entries)
    except BaseException:
        (path/marker).unlink()
        raise
