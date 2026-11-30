"""Transfers preserve frozen final tasks while validating real destination hardware."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from data import canonical_hash
from file_utils import write_json, file_hash
from study_protocol import make_final_plan, write_final_files, make_freeze
from study_results import seal_result, read_result
from study_transfer import (transfer_record, validate_transfer, provenance,
                            verify_result, execute_transfer, execute_worker)
from test_study import fixture, lr_results, result


class TransferTests(unittest.TestCase):
    def setup_case(self, root):
        protocol, lr = fixture(root)
        lr_results(root/'lr', lr)
        final = make_final_plan(lr, [root/'lr'])
        plan_path, freeze = root/'final.json', protocol/'freeze.json'
        write_final_files(final, plan_path, freeze)
        env = {'gpu': 'NVIDIA GeForce RTX 3060', 'fixture': 'destination-environment'}
        receipt = root/'admission.json'
        write_json(receipt, {'schema_version': 2, 'protocol_version': final['common']['protocol_version'],
            'status': 'passed', 'executor': 'rtx3060', 'plan_hash': lr['plan_hash'],
            'source_hash': lr['common']['source_hash'],
            'profile_hash': canonical_hash(lr['common']['profile']), 'environment': env})
        args = SimpleNamespace(plan=plan_path, protocol=protocol, freeze=freeze,
            assigned_executor='rtx3090', actual_executor='rtx3060', admission=receipt,
            output=root/'final-results', reason='User requested hardware transfer', retry_failed=False)
        return lr, final, env, args

    def test_record_binds_exact_seed_tasks_release_admission_and_runner(self):
        with tempfile.TemporaryDirectory() as d:
            lr, final, env, args = self.setup_case(Path(d))
            record = transfer_record(final, 'rtx3090', 'rtx3060', file_hash(args.admission),
                                     args.reason, '2026-11-29T00:00:00+00:00')
            self.assertEqual(record['seeds'], [43])
            self.assertEqual(len(record['run_ids']), 6)
            self.assertEqual(record['freeze_hash'], make_freeze(final)['freeze_hash'])
            self.assertEqual(validate_transfer(record, final, 'rtx3090', file_hash(args.admission)), record)
            for key, value in [('actual_executor', 'rtx4070ti'), ('runner_sha256', '0'*64),
                               ('run_ids', record['run_ids'][:-1]), ('seeds', [44])]:
                changed = deepcopy(record)
                changed[key] = value
                changed['transfer_hash'] = canonical_hash({k: v for k, v in changed.items() if k != 'transfer_hash'})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate_transfer(changed, final, 'rtx3090', file_hash(args.admission), 'rtx3060')
            with self.assertRaises(ValueError):
                validate_transfer(record, final, 'rtx3090', '0'*64)
            with self.assertRaises(ValueError):
                transfer_record(lr, 'rtx3090', 'rtx3060', '0'*64, args.reason, 'date')
            with self.assertRaises(ValueError):
                transfer_record(final, 'rtx3060', 'rtx3060', '0'*64, args.reason, 'date')

    def test_queue_runs_all_six_original_tasks_with_truthful_sealed_gpu_then_skips(self):
        with tempfile.TemporaryDirectory() as d:
            _, final, env, args = self.setup_case(Path(d))
            original = deepcopy(final)
            commands = []

            def worker(command, **kwargs):
                commands.append(command)
                self.assertIn('--worker', command)
                self.assertNotIn('study_train.py', [Path(part).name for part in command])
                value = lambda flag: command[command.index(flag)+1]
                self.assertEqual(value('--executor'), 'rtx3090')
                record = json.loads(Path(value('--transfer')).read_text())
                self.assertEqual(record['actual_executor'], 'rtx3060')
                run = next(r for r in final['runs'] if r['run_id'] == value('--run-id'))
                self.assertEqual(run['seed'], 43)
                output = Path(value('--output'))

                def seal_with_environment(path, plan, task):
                    (Path(path)/'environment.json').write_text(json.dumps({**env, 'execution_transfer': provenance(record)}))
                    return seal_result(path, plan, task)

                with patch('test_study.seal_result', side_effect=seal_with_environment):
                    result(output, final, run)
                return SimpleNamespace(returncode=0)

            with patch('study_transfer.environment', return_value=env), \
                    patch('study_transfer.subprocess.run', side_effect=worker):
                self.assertEqual(execute_transfer(args, final), 0)
                self.assertEqual(len(commands), 6)
                self.assertEqual(execute_transfer(args, final), 0)
                self.assertEqual(len(commands), 6, 'Resolved results must be skipped')
            self.assertEqual(final, original)
            root = args.output/'rtx3090'
            record = json.loads((root/'execution-transfer.json').read_text())
            for run in (r for r in final['runs'] if r['executor'] == 'rtx3090'):
                attempt = next((root/'runs'/run['run_id']/'attempts').iterdir())
                self.assertEqual(verify_result(attempt, final, run, record, env)['status']['status'], 'trained')
                with self.assertRaisesRegex(ValueError, 'provenance'):
                    verify_result(attempt, final, run, record, {'gpu': 'NVIDIA GeForce RTX 3090'})

    def test_wrong_destination_gpu_is_rejected_before_record_or_launch(self):
        with tempfile.TemporaryDirectory() as d:
            _, final, env, args = self.setup_case(Path(d))
            with patch('study_transfer.environment', return_value={**env, 'gpu': 'NVIDIA GeForce RTX 3090'}), \
                    patch('study_transfer.subprocess.run') as launch:
                with self.assertRaisesRegex(ValueError, 'actual GPU'):
                    execute_transfer(args, final)
                launch.assert_not_called()
            self.assertFalse(args.output.exists())

    def test_worker_uses_original_seed_model_data_arguments_and_environment(self):
        with tempfile.TemporaryDirectory() as d:
            _, final, env, args = self.setup_case(Path(d))
            record = transfer_record(final, 'rtx3090', 'rtx3060', file_hash(args.admission), args.reason, 'date')
            run = next(r for r in final['runs'] if r['executor'] == 'rtx3090')
            args.run_id = run['run_id']
            args.output = Path(d)/'worker-output'
            labels = json.loads((args.protocol/'data_manifest.json').read_text())['label_names']
            source = SimpleNamespace(features={'label': SimpleNamespace(names=labels)})
            with patch('study_transfer.environment', return_value=env), \
                    patch('study_train.configure_runtime') as configure, \
                    patch('data.official_train', return_value=source), \
                    patch('data.ManifestDataset') as dataset, \
                    patch('transformers.AutoImageProcessor.from_pretrained'), \
                    patch('study_configs.load_model') as load, \
                    patch('study_train.training_arguments') as settings, \
                    patch('study_train.execute_training', return_value='trained') as train, \
                    patch('study_transfer.verify_result'):
                self.assertEqual(execute_worker(args, final, record), 0)
            configure.assert_called_once_with(43)
            self.assertEqual(load.call_args.args[:3], (run['config'], 43, final['common']['model_revision']))
            self.assertEqual([c.args[2:] for c in dataset.call_args_list],
                             [('train', dataset.call_args_list[0].args[3], 43),
                              ('val', dataset.call_args_list[1].args[3], 43)])
            settings.assert_called_once_with(final, run, args.output)
            self.assertEqual(train.call_args.args[5:7], (final, run))
            self.assertEqual(train.call_args.args[7], {**env, 'execution_transfer': provenance(record)})


if __name__ == '__main__':
    unittest.main()
