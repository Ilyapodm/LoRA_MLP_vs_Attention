"""Evaluation gate, manifest/prediction identity, CPU integration and immutable training."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from data import canonical_hash, read_manifest
from file_utils import write_json, file_hash
from study_protocol import make_final_plan, write_final_files
from study_results import seal_result
from evaluation_protocol import (create_gate, validate_gate, prediction_metrics,
                                 read_evaluation, training_index, artifact_inventory, seal_evaluation)
from evaluation_data import prepare_test_manifest, validate_test_manifest, EvaluationDataset
from evaluate import evaluation_config, evaluate_attempt, infer, queue, load_best
from test_study import fixture, lr_results, result


def completed_fixture(root):
    protocol, lr = fixture(root)
    lr_results(root/'lr', lr)
    final = make_final_plan(lr, [root/'lr'])
    plan_path, freeze = root/'final.json', protocol/'freeze.json'
    write_final_files(final, plan_path, freeze)
    envs = {name: {'gpu': 'NVIDIA GeForce RTX '+gpu} for name, gpu in
            [('rtx3060', '3060'), ('rtx3090', '3090'), ('rtx4070ti', '4070 Ti')]}
    roots = [root/'final-results'/gpu for gpu in envs]
    for run in final['runs']:
        target = root/'final-results'/run['executor']/'runs'/run['run_id']/'attempts'/'fixture'

        def seal_env(path, plan, task):
            (path/'environment.json').write_text(json.dumps(envs[task['executor']]))
            return seal_result(path, plan, task)

        with patch('test_study.seal_result', side_effect=seal_env):
            result(target, final, run)
    gate = create_gate(final, freeze, protocol, roots, 'rtx3060', envs['rtx3060'])
    return SimpleNamespace(plan=final, plan_path=plan_path, freeze=freeze, protocol=protocol,
                           roots=roots, gate=gate, environment=envs['rtx3060'])


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gate_requires_all18_and_binds_weights_sources_freeze_environment(self):
        with tempfile.TemporaryDirectory() as d:
            f = completed_fixture(Path(d))
            locations = validate_gate(f.gate, f.plan, f.freeze, f.protocol, f.roots, f.environment)
            self.assertEqual(len(locations), 18)
            self.assertEqual(len(f.gate['training_index']), 18)
            with self.assertRaisesRegex(ValueError, 'environment changed'):
                validate_gate(f.gate, f.plan, f.freeze, f.protocol, f.roots, {'gpu': 'changed'})
            changed = deepcopy(f.gate)
            changed['profile']['batch_size'] = 16
            changed['gate_hash'] = canonical_hash({k: v for k, v in changed.items() if k != 'gate_hash'})
            with self.assertRaisesRegex(ValueError, 'gate differs'):
                validate_gate(changed, f.plan, f.freeze, f.protocol, f.roots)
            with patch('evaluation_protocol.evaluation_sources', return_value={'changed': '0'*64}):
                with self.assertRaisesRegex(ValueError, 'gate differs'):
                    validate_gate(f.gate, f.plan, f.freeze, f.protocol, f.roots)
            first = next(iter(locations.values()))
            (first/'TRAINED').unlink()
            with self.assertRaisesRegex(ValueError, 'Need all 18'):
                validate_gate(f.gate, f.plan, f.freeze, f.protocol, f.roots)

    def test_test_loader_is_not_opened_when_gate_is_incomplete(self):
        import evaluate
        with tempfile.TemporaryDirectory() as d:
            f = completed_fixture(Path(d))
            gate_path = Path(d)/'evaluation.json'
            write_json(gate_path, f.gate)
            _, locations = training_index(f.plan, f.roots)
            (next(iter(locations.values()))/'TRAINED').unlink()
            args = ['evaluate.py', '--prepare-test', '--plan', str(f.plan_path), '--protocol', str(f.protocol),
                    '--final-freeze', str(f.freeze), '--gate', str(gate_path), '--test-manifest', str(Path(d)/'test.json'),
                    '--results', *map(str, f.roots)]
            with patch('sys.argv', args), patch('evaluate.environment', return_value=f.environment), \
                    patch('evaluation_data.official_test') as loader:
                with self.assertRaises(ValueError):
                    evaluate.main()
                loader.assert_not_called()
            self.assertFalse((Path(d)/'test.json').exists())

    def test_test_manifest_exact_rows_class_counts_hashes_and_overlap_diagnostics(self):
        with tempfile.TemporaryDirectory() as d:
            f = completed_fixture(Path(d))
            train = read_manifest(f.protocol/'data_manifest.json')
            raw = io.BytesIO(); Image.new('RGB', (2, 2), (120, 10, 50)).save(raw, format='PNG')
            payload = raw.getvalue()

            class Source:
                features = {'label': SimpleNamespace(names=f.gate['label_names'])}
                def __len__(self): return 25250
                def __getitem__(self, index): return {'image': {'bytes': payload}, 'label': index//250}

            manifest = prepare_test_manifest(Source(), f.gate, train)
            self.assertEqual(len(manifest['entries']), 25250)
            self.assertEqual(manifest['content_diagnostics']['duplicate_test_hashes'],
                             {hashlib.sha256(payload).hexdigest(): 25250})
            self.assertEqual(manifest['content_diagnostics']['exact_image_overlaps'], [])
            self.assertEqual(validate_test_manifest(manifest, f.gate, train), manifest)
            changed = deepcopy(manifest)
            changed['entries'][0], changed['entries'][1] = changed['entries'][1], changed['entries'][0]
            changed['manifest_hash'] = canonical_hash({k: v for k, v in changed.items() if k != 'manifest_hash'})
            with self.assertRaisesRegex(ValueError, 'row/ID'):
                validate_test_manifest(changed, f.gate, train)
            processor = SimpleNamespace(image_mean=[.5]*3, image_std=[.5]*3)
            dataset = EvaluationDataset(Source(), manifest['entries'][:2], processor, f.gate['label_names'])
            torch.testing.assert_close(dataset[0]['pixel_values'], dataset[0]['pixel_values'], rtol=0, atol=0)
            wrong = deepcopy(manifest['entries'][:2]); wrong[0]['image_sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'source differs'):
                EvaluationDataset(Source(), wrong, processor, f.gate['label_names'])[0]

    def test_predictions_reject_reordering_labels_noninteger_classes_and_false_correct(self):
        entries = [{'sample_id': 'a', 'label': 0}, {'sample_id': 'b', 'label': 1}]
        metrics, correct = prediction_metrics(np.array(['a','b']), np.array([0,1]), np.array([0,2]), entries)
        self.assertEqual(metrics, {'correct_count': 1, 'sample_count': 2, 'accuracy': .5})
        self.assertEqual(correct.tolist(), [True,False])
        for ids, labels, pred in [(np.array(['b','a']), np.array([1,0]), np.array([1,0])),
                                 (np.array(['a','a']), np.array([0,1]), np.array([0,1])),
                                 (np.array(['a','b']), np.array([0,0]), np.array([0,1])),
                                 (np.array(['a','b']), np.array([0,1]), np.array([0.,1.])),
                                 (np.array(['a','b']), np.array([0,1]), np.array([0,101]))]:
            with self.subTest(ids=ids.tolist(), pred=pred.tolist()), self.assertRaises(ValueError):
                prediction_metrics(ids, labels, pred, entries)

    def test_cpu_integration_seals_predictions_and_preserves_training(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); f = completed_fixture(root)
            before, _ = training_index(f.plan, f.roots)
            run = f.plan['runs'][0]
            entries = [{'sample_id': 'sample'+str(i), 'label': i%3} for i in range(5)]

            class Dataset:
                def __len__(self): return len(entries)
                def __getitem__(self, index):
                    return {'pixel_values': torch.tensor([float(index%3)]), 'labels': index%3, 'index': index}

            class Model(torch.nn.Module):
                def forward(self, pixel_values):
                    logits = torch.zeros(len(pixel_values), 101)
                    logits.scatter_(1, pixel_values.long(), 10)
                    return {'logits': logits}

            config = evaluation_config(f.gate, run, 'validation', 'fixture-manifest', 5)
            verify = lambda: validate_gate(f.gate, f.plan, f.freeze, f.protocol, f.roots)
            result = evaluate_attempt(Model(), Dataset(), entries, {'batch_size': 2}, root/'evaluation', config,
                                      verify, use_cpu=True, expected_validation_count=5)
            self.assertEqual(result['metrics']['correct_count'], 5)
            self.assertEqual(result['metrics']['validation_delta_correct'], 0)
            self.assertTrue((root/'evaluation/VALIDATED').exists())
            self.assertFalse((root/'evaluation/EVALUATED').exists())
            again = infer(Model(), Dataset(), entries, {'batch_size': 3}, use_cpu=True)
            with np.load(root/'evaluation/predictions.npz', allow_pickle=False) as saved:
                for key in saved.files: np.testing.assert_array_equal(saved[key], again[0][key])
            self.assertEqual(before, training_index(f.plan, f.roots)[0])
            with self.assertRaises(FileExistsError):
                evaluate_attempt(Model(), Dataset(), entries, {'batch_size': 2}, root/'evaluation', config, verify, use_cpu=True)
            (root/'evaluation/metrics.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                read_evaluation(root/'evaluation', config, entries)
            test_config = {**config, 'split': 'test', 'scientific_result': True}
            with self.assertRaisesRegex(ValueError, 'CPU fixtures'):
                evaluate_attempt(Model(), Dataset(), entries, {'batch_size': 2}, root/'cpu-test', test_config, verify, use_cpu=True)

    def test_nonfinite_logits_and_changed_inputs_never_complete(self):
        class Dataset:
            def __len__(self): return 1
            def __getitem__(self, index): return {'pixel_values': torch.ones(1), 'labels': 0, 'index': index}
        class Model(torch.nn.Module):
            def forward(self, pixel_values): return {'logits': torch.full((1,101), float('nan'))}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'failed'
            config = {'scientific_result': False, 'sample_count': 1, 'split': 'validation', 'environment': {}}
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                evaluate_attempt(Model(), Dataset(), [{'sample_id':'a','label':0}], {'batch_size':1}, out,
                                 config, lambda:None, use_cpu=True)
            self.assertFalse((out/'VALIDATED').exists())
            self.assertEqual(json.loads((out/'status.json').read_text())['status'], 'failed')
            class FiniteModel(torch.nn.Module):
                def forward(self, pixel_values): return {'logits': torch.zeros(1,101)}
            def changed(): raise ValueError('training inputs changed')
            with self.assertRaisesRegex(ValueError, 'training inputs changed'):
                evaluate_attempt(FiniteModel(), Dataset(), [{'sample_id':'a','label':0}], {'batch_size':1},
                                 Path(d)/'changed', config, changed, use_cpu=True)
            self.assertFalse((Path(d)/'changed/VALIDATED').exists())

    def test_queue_runs_worker_command_verifies_then_skips_and_rejects_duplicate(self):
        import evaluate
        with tempfile.TemporaryDirectory() as d:
            f = completed_fixture(Path(d))
            entries = read_manifest(f.protocol/'data_manifest.json')['val']
            run = f.plan['runs'][0]
            args = SimpleNamespace(output=Path(d)/'validation', split='validation', run_id=run['run_id'],
                retry_failed=False, plan=f.plan_path, protocol=f.protocol, final_freeze=f.freeze,
                gate=Path(d)/'gate.json', test_manifest=Path(d)/'not-opened.json', results=f.roots)
            commands = []
            class Dataset:
                def __len__(self): return len(entries)
                def __getitem__(self, i): return {'pixel_values':torch.zeros(1), 'labels':entries[i]['label'], 'index':i}
            class Model(torch.nn.Module):
                def forward(self, pixel_values): return {'logits':torch.zeros(len(pixel_values),101)}
            def worker(command, **kwargs):
                commands.append(command)
                self.assertIn('--worker', command)
                self.assertEqual(command[command.index('--split')+1], 'validation')
                out = Path(command[command.index('--output')+1])
                config = evaluation_config(f.gate, run, 'validation', 'fixture', len(entries))
                evaluate_attempt(Model(), Dataset(), entries, {'batch_size':32}, out, config, lambda:None, use_cpu=True)
                return SimpleNamespace(returncode=0)
            data = (f.plan, f.gate, {}, entries, 'fixture')
            with patch('evaluate.context', return_value=data), patch('evaluate.environment', return_value=f.environment), \
                    patch('evaluate.subprocess.run', side_effect=worker):
                queue(args); queue(args)
                self.assertEqual(len(commands), 1)
                attempt = next((args.output/run['run_id']/'attempts').iterdir())
                import shutil
                shutil.copytree(attempt, attempt.with_name('duplicate'))
                with self.assertRaisesRegex(ValueError, 'Duplicate'):
                    queue(args)

    def test_false_correctness_cannot_be_sealed_even_with_recomputed_file_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            entries = [{'sample_id':'a','label':0}]
            config = {'split':'validation','scientific_result':False,'sample_count':1,'environment':{}}
            for name, value in {'config.json':config,'environment.json':{},
                'metrics.json':{'correct_count':1,'sample_count':1,'accuracy':1.0},
                'status.json':{'status':'evaluated','split':'validation'}}.items(): write_json(out/name,value)
            np.savez_compressed(out/'predictions.npz',sample_ids=np.array(['a']),labels=np.array([0]),
                                predicted_classes=np.array([0]),correct=np.array([False]))
            with self.assertRaisesRegex(ValueError, 'correctness vector'):
                seal_evaluation(out,config,entries)
            self.assertFalse((out/'VALIDATED').exists())

    def test_actual_vit_lp_and_peft_best_reload_without_network_or_training(self):
        from transformers import ViTConfig, ViTForImageClassification
        from safetensors.torch import save_file
        from study_configs import MODEL_ID, CONFIGS, configure_model, active_head
        with tempfile.TemporaryDirectory() as d:
            f = completed_fixture(Path(d))
            labels = f.gate['label_names']
            for name in ('LP','B-iso'):
                base = ViTForImageClassification(ViTConfig(num_labels=101,attn_implementation='sdpa'))
                base.config._name_or_path = MODEL_ID
                base.name_or_path = MODEL_ID
                model = configure_model(base,CONFIGS[name],43)
                with torch.no_grad(): active_head(model).bias.fill_(.25)
                directory = Path(d)/name; directory.mkdir()
                if name=='LP':
                    save_file({'classifier.weight':active_head(model).weight.detach().clone(),
                               'classifier.bias':active_head(model).bias.detach().clone()},str(directory/'head.safetensors'))
                else:
                    model.peft_config['default'].revision=f.plan['common']['model_revision']
                    with torch.no_grad():
                        for key,p in model.named_parameters():
                            if 'lora_B.' in key:p.fill_(.01)
                    model.save_pretrained(directory,safe_serialization=True)
                expected_bias = active_head(model).bias.detach().clone()
                del model,base
                fresh = ViTForImageClassification(ViTConfig(num_labels=101,attn_implementation='sdpa'))
                run = next(r for r in f.plan['runs'] if r['config']==name)
                with patch('transformers.ViTForImageClassification.from_pretrained',return_value=fresh):
                    restored=load_best(f.plan,run,directory,labels)
                torch.testing.assert_close(active_head(restored).bias,expected_bias,rtol=0,atol=0)
                self.assertFalse(any(p.requires_grad for p in restored.parameters()))
                self.assertFalse(restored.training)
                del restored,fresh


if __name__ == '__main__': unittest.main()
