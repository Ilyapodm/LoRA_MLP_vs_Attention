"""Held-out manifest and deterministic inference dataset; callers must pass the all18 gate."""
from collections import Counter
import hashlib
import io
import re

from data import DATASET_ID, canonical_hash, image_bytes, make_transform
from study_protocol import seal_hash


def official_test(revision):
    from datasets import Image, load_dataset
    if not re.fullmatch('[0-9a-f]{40}', revision or ''):
        raise ValueError('Expected immutable dataset revision')
    return load_dataset(DATASET_ID, revision=revision, split='validation').cast_column('image', Image(decode=False))


def validate_test_manifest(manifest, gate, training_manifest):
    if (manifest.get('schema_version'), manifest.get('split'), manifest.get('gate_hash'),
            manifest.get('dataset_revision'), manifest.get('label_names')) != (
            1, 'validation', gate['gate_hash'], gate['dataset_revision'], gate['label_names']):
        raise ValueError('Test manifest differs from evaluation gate')
    if canonical_hash({k: v for k, v in manifest.items() if k != 'manifest_hash'}) != manifest.get('manifest_hash'):
        raise ValueError('Test manifest hash mismatch')
    entries = manifest['entries']
    if len(entries) != 25250 or Counter(e['label'] for e in entries) != Counter({i: 250 for i in range(101)}):
        raise ValueError('Expected25250 test images and250 images/class')
    train_ids = {e['sample_id'] for split in ('train', 'val') for e in training_manifest[split]}
    overlaps = []
    known = {split: {e['image_sha256'] for e in training_manifest[split]} for split in ('train', 'val')}
    hashes = Counter()
    for index, entry in enumerate(entries):
        identity = f'{DATASET_ID}@{gate["dataset_revision"]}/validation/{index}'
        if (type(entry['row_index']) is not int or entry['row_index'] != index
                or entry['sample_id'] != identity or identity in train_ids
                or type(entry['label']) is not int or not re.fullmatch('[0-9a-f]{64}', entry['image_sha256'])):
            raise ValueError('Invalid test row/ID/label/image hash')
        hashes[entry['image_sha256']] += 1
        for split in ('train', 'val'):
            if entry['image_sha256'] in known[split]:
                overlaps.append({'sample_id': identity, 'training_split': split, 'image_sha256': entry['image_sha256']})
    expected = {'exact_image_overlaps': overlaps,
                'duplicate_test_hashes': {h: n for h, n in sorted(hashes.items()) if n > 1},
                'policy': 'retain-all-official-test-rows-and-report-overlap; no-posthoc-filtering'}
    if manifest['content_diagnostics'] != expected:
        raise ValueError('Incorrect test overlap diagnostics')
    return manifest


def prepare_test_manifest(source, gate, training_manifest):
    from PIL import Image
    if len(source) != 25250 or source.features['label'].names != gate['label_names']:
        raise ValueError('Test source length or class mapping differs')
    entries, overlaps, hashes = [], [], Counter()
    known = {split: {e['image_sha256'] for e in training_manifest[split]} for split in ('train', 'val')}
    for index in range(len(source)):
        row = source[index]
        raw = image_bytes(row['image'])
        with Image.open(io.BytesIO(raw)) as image:
            image.convert('RGB').load()
        digest = hashlib.sha256(raw).hexdigest()
        identity = f'{DATASET_ID}@{gate["dataset_revision"]}/validation/{index}'
        entries.append({'sample_id': identity, 'row_index': index, 'label': int(row['label']), 'image_sha256': digest})
        hashes[digest] += 1
        for split in ('train', 'val'):
            if digest in known[split]:
                overlaps.append({'sample_id': identity, 'training_split': split, 'image_sha256': digest})
        if (index+1) % 2500 == 0:
            print('TEST MANIFEST', index+1, '/', len(source), flush=True)
    manifest = seal_hash({'schema_version': 1, 'split': 'validation', 'gate_hash': gate['gate_hash'],
        'dataset_revision': gate['dataset_revision'], 'label_names': gate['label_names'], 'entries': entries,
        'content_diagnostics': {'exact_image_overlaps': overlaps,
            'duplicate_test_hashes': {h: n for h, n in sorted(hashes.items()) if n > 1},
            'policy': 'retain-all-official-test-rows-and-report-overlap; no-posthoc-filtering'}}, 'manifest_hash')
    return validate_test_manifest(manifest, gate, training_manifest)


class EvaluationDataset:
    def __init__(self, source, entries, processor, label_names):
        if source.features['label'].names != label_names:
            raise ValueError('Source class mapping differs')
        self.source, self.entries = source, entries
        self.transform = make_transform(processor, training=False)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        from PIL import Image
        entry = self.entries[index]
        row = self.source[entry['row_index']]
        raw = image_bytes(row['image'])
        if int(row['label']) != entry['label'] or hashlib.sha256(raw).hexdigest() != entry['image_sha256']:
            raise ValueError('Inference source differs from manifest: '+entry['sample_id'])
        with Image.open(io.BytesIO(raw)) as image:
            pixels = self.transform(image.convert('RGB'))
        return {'pixel_values': pixels, 'labels': entry['label'], 'index': index}


def collate_evaluation(examples):
    import torch
    return {'pixel_values': torch.stack([e['pixel_values'] for e in examples]),
            'labels': torch.tensor([e['labels'] for e in examples], dtype=torch.long),
            'indices': [e['index'] for e in examples]}
