"""Explicit final-task reassignment; keep the scientific freeze and record actual hardware.

This optional execution layer is separately hashed. It calls the original frozen
Trainer/model/data recipe and validates the destination GPU's original admission.
The plan's executor remains the logical assignment; environment.json records the
real GPU plus a hash-bound transfer record. No receipt or frozen source is edited.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from data import canonical_hash
from file_utils import file_hash, write_json
from study_protocol import read_plan, validate_freeze, make_freeze, seal_hash
from study_queue import validate_admission, execute_queue
from study_results import read_result
from study_runtime import EXECUTORS, environment, queue_lock


def transfer_record(plan, assigned, actual, admission_hash, reason, authorized_at):
    if plan['stage'] != 'final' or assigned not in EXECUTORS or actual not in EXECUTORS:
        raise ValueError('Transfer requires a final plan and known executors')
    if assigned == actual or not reason.strip():
        raise ValueError('Specify different source/destination executors and a reason')
    runs = [r for r in plan['runs'] if r['executor'] == assigned]
    return seal_hash({'schema_version': 1, 'stage': 'final-execution-transfer',
        'plan_hash': plan['plan_hash'], 'freeze_hash': make_freeze(plan)['freeze_hash'],
        'source_hash': plan['common']['source_hash'],
        'profile_hash': canonical_hash(plan['common']['profile']),
        'assigned_executor': assigned, 'actual_executor': actual,
        'run_ids': [r['run_id'] for r in runs], 'seeds': sorted({r['seed'] for r in runs}),
        'destination_admission_sha256': admission_hash,
        'runner_sha256': file_hash(__file__), 'reason': reason,
        'authorized_at_utc': authorized_at,
        'scientific_recipe_changed': False,
        'limitation': 'Execution hardware differs from the original assignment. Use actual '
                      'environment for hardware/time comparisons; keep the same seed and all methods.'},
        'transfer_hash')


def validate_transfer(record, plan, assigned, admission_hash, actual=None):
    actual = record['actual_executor'] if actual is None else actual
    expected = transfer_record(plan, assigned, actual, admission_hash,
                               record['reason'], record['authorized_at_utc'])
    if record != expected:
        raise ValueError('Transfer record differs from plan, runner, assignment or admission')
    return record


def provenance(record):
    return {key: record[key] for key in ('transfer_hash', 'assigned_executor', 'actual_executor',
                                       'destination_admission_sha256', 'runner_sha256')}


def verify_result(path, plan, run, record, destination_environment):
    result = read_result(path, plan, run)
    actual = json.loads((Path(path)/'environment.json').read_text())
    if actual != {**destination_environment, 'execution_transfer': provenance(record)}:
        raise ValueError('Transferred result has incorrect hardware/transfer provenance')
    return result


def execute_worker(args, plan, record):
    from transformers import AutoImageProcessor
    from study_configs import MODEL_ID, load_model
    from data import read_manifest, official_train, ManifestDataset, collate_fn
    from study_train import configure_runtime, training_arguments, execute_training
    import time

    candidates = [r for r in plan['runs'] if r['run_id'] == args.run_id
                  and r['executor'] == args.assigned_executor]
    if len(candidates) != 1 or args.run_id not in record['run_ids']:
        raise ValueError('Task is not covered by this transfer')
    if args.output.exists():
        raise FileExistsError('Worker output exists; use a fresh attempt')
    current = environment()
    validate_admission(args.admission, plan, record['actual_executor'], current)
    run, common = candidates[0], plan['common']
    configure_runtime(run['seed'])
    start = time.perf_counter()
    manifest = read_manifest(args.protocol/'data_manifest.json')
    source = official_train(common['dataset_revision'])
    if source.features['label'].names != manifest['label_names']:
        raise ValueError('Dataset class order differs from the frozen manifest')
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID, revision=common['model_revision'], use_fast=False)
    train = ManifestDataset(source, manifest, 'train', processor, run['seed'])
    val = ManifestDataset(source, manifest, 'val', processor, run['seed'])
    model = load_model(run['config'], run['seed'], common['model_revision'], manifest['label_names'])
    settings = training_arguments(plan, run, args.output)
    # Bind the transfer to the normal training checksum inventory via environment.json.
    recorded_environment = {**current, 'execution_transfer': provenance(record)}
    print('TRANSFER WORKER:', args.assigned_executor, '->', record['actual_executor'],
          current['gpu'], 'seed', run['seed'], flush=True)
    status = execute_training(model, train, val, settings, args.output, plan, run,
                              recorded_environment, collate_fn, processor,
                              time.perf_counter()-start)
    verify_result(args.output, plan, run, record, current)
    return 3 if status == 'numerical_invalid' else 0


def execute_transfer(args, plan):
    current = environment()
    receipt = validate_admission(args.admission, plan, args.actual_executor, current)
    output = args.output or Path('results/v2/final')
    root = output.resolve()/args.assigned_executor
    if (output.resolve()/args.actual_executor/'queue.lock').exists():
        raise RuntimeError('Destination executor has an active/stale queue lock; inspect it first')
    record_path = root/'execution-transfer.json'
    admission_hash = file_hash(args.admission)
    with queue_lock(Path(__file__).resolve().parent/'.runtime'/('transfer-gpu-'+args.actual_executor)):
        root.mkdir(parents=True, exist_ok=True)
        if record_path.exists():
            record = validate_transfer(json.loads(record_path.read_text()), plan,
                                        args.assigned_executor, admission_hash, args.actual_executor)
            if record['reason'] != args.reason:
                raise ValueError('Use the original transfer reason when resuming')
        else:
            if (root/'runs').exists():
                raise ValueError('Existing results require an explicit intake before transfer')
            record = transfer_record(plan, args.assigned_executor, args.actual_executor,
                admission_hash, args.reason, datetime.now(timezone.utc).isoformat())
            write_json(record_path, record)
        print('EXECUTION TRANSFER:', args.assigned_executor, '->', args.actual_executor,
              current['gpu'], 'seeds', record['seeds'], flush=True)
        print('TRANSFER HASH:', record['transfer_hash'], flush=True)
        for run in (r for r in plan['runs'] if r['executor'] == args.assigned_executor):
            for marker in (root/'runs'/run['run_id']).glob('attempts/*/TRAINED'):
                verify_result(marker.parent, plan, run, record, receipt['environment'])

        def launch(command, log):
            # Reuse the frozen coordinator's attempt/retry/stop rules and exact tasks.
            worker = [command[0], '-u', '-B', str(Path(__file__).resolve()),
                      '--worker', '--transfer', str(record_path.resolve()), *command[2:]]
            return subprocess.run(worker, stdout=log, stderr=subprocess.STDOUT).returncode

        results = execute_queue(plan, args.plan, args.freeze, args.protocol,
            args.assigned_executor, root, args.admission, args.retry_failed, launch=launch)
        for result in results:
            verify_result(result['path'], plan, result['run'], record, receipt['environment'])
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--worker', action='store_true')
    parser.add_argument('--plan', type=Path, default=Path('final-runs-v2.json'))
    parser.add_argument('--protocol', type=Path, default=Path('artifacts/protocol'))
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--assigned-executor', '--executor', dest='assigned_executor',
                        choices=EXECUTORS, required=True)
    parser.add_argument('--actual-executor', choices=EXECUTORS)
    parser.add_argument('--admission', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--transfer', type=Path)
    parser.add_argument('--reason')
    parser.add_argument('--run-id')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    args.freeze = args.freeze or args.protocol/'freeze-v2.json'
    plan = read_plan(args.plan, args.protocol)
    if plan['stage'] != 'final':
        parser.error('Only final assignments may be transferred')
    validate_freeze(args.freeze, plan)
    if args.worker:
        if not args.transfer or not args.output or not args.run_id:
            parser.error('Worker requires --transfer, --output and --run-id')
        record = validate_transfer(json.loads(args.transfer.read_text()), plan,
                                   args.assigned_executor, file_hash(args.admission))
        return execute_worker(args, plan, record)
    if not args.actual_executor or not args.reason:
        parser.error('--run requires --actual-executor and --reason')
    return execute_transfer(args, plan)


if __name__ == '__main__':
    raise SystemExit(main())
