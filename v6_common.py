"""Frozen corpus identity and shared four-arm protocol (train/validation only)."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

from full_policy import KINDS
from tenhou_pipeline import array_batches, ENCODING
from train_tenhou_imitation import permute_suits
from v4_statistics import sha256

MANIFEST_SHA = '7742b579c83b0599e108901189d8682e27900cfc065e317e01ae0fa33569b582'
BASELINE_SHA = '1779c1ee573bcf362b748158223bb9a1410ba1d06da9b1045bd6722bd31d28f2'
WEIGHTS_SHA = '93fba8b1999a977d323a7df400e46f5060b988c5beaad5f20a0942ac495d1477'
SEEDS = (20261030, 20261031, 20261101)
ARMS = {'A': (128, 4, 4, 'old'), 'B': (128, 4, 4, 'new'),
        'C': (256, 8, 8, 'old'), 'D': (256, 8, 8, 'new')}
OUTPUT_ROOT = Path(__file__).resolve().parent / 'v6_20261030'


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def new_output(path):
    path = Path(path).resolve()
    if OUTPUT_ROOT.resolve() not in path.parents:
        raise ValueError('Outputs must be a new subdirectory of v6_20261030')
    path.mkdir(parents=True, exist_ok=False)
    return path


def corpus(root, expected_sha=MANIFEST_SHA):
    root = Path(root)
    if sha256(root / 'dataset_manifest.json') != expected_sha:
        raise ValueError('Dataset manifest SHA256 mismatch')
    manifest = json.loads((root / 'dataset_manifest.json').read_text('utf-8'))
    if manifest.get('schema') != ENCODING:
        raise ValueError('Dataset feature schema mismatch')
    # Only select train/validation. Never open test/gold files.
    sets = {s: [r for r in manifest['games'] if r['split'] == s] for s in ('train', 'validation')}
    for split, records in sets.items():
        ids = [r['id'] for r in records]
        if not records or len(ids) != len(set(ids)):
            raise ValueError('Missing split or duplicate game IDs')
        for record in records:
            if Path(record['id']).name != record['id'] or '/' in record['id'] or '\\' in record['id']:
                raise ValueError('Unsafe shard ID')
            if record.get('samples') != sum(record['label_counts'].values()):
                raise ValueError('Manifest sample/count disagreement')
    if set(r['id'] for r in sets['train']) & set(r['id'] for r in sets['validation']):
        raise ValueError('Overlapping splits')
    if expected_sha == MANIFEST_SHA:
        actual = [(len(sets[s]), sum(r['samples'] for r in sets[s])) for s in sets]
        if actual != [(1890, 1174080), (63, 39716)]:
            raise ValueError('Frozen corpus counts changed')
    counts = Counter()
    for record in sets['train']:
        counts.update(record['label_counts'])
    maximum = max(counts.values())
    weights = np.array([min(5., math.sqrt(maximum / max(1, counts[k]))) for k in KINDS], dtype='<f8')
    import hashlib
    if expected_sha == MANIFEST_SHA and hashlib.sha256(weights.tobytes()).hexdigest() != WEIGHTS_SHA:
        raise ValueError('Frozen class weights hash mismatch')
    return sets, weights


def epoch_rng(seed, epoch, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, stream]))


def training_batches(root, records, seed, epoch, cache):
    rng, suit_rng = epoch_rng(seed, epoch, 0), epoch_rng(seed, epoch, 1)
    for inputs, labels, kinds in array_batches(root, records, rng, 256, cache):
        yield permute_suits(inputs, suit_rng.permutation(3).tolist()), labels, kinds


def epoch_updates(records, seed, epoch):
    records = list(records)
    epoch_rng(seed, epoch, 0).shuffle(records)
    return sum(math.ceil(sum(r['samples'] for r in records[i:i + 8]) / 256)
               for i in range(0, len(records), 8))


def run_config(arm, seed, profile='original'):
    if profile not in ('original', 'dropout010'):
        raise ValueError('Unsupported training profile')
    if profile == 'dropout010' and arm != 'D':
        raise ValueError('dropout010 is fixed to D: 256/8/8 and new recipe')
    width, layers, heads, recipe = ARMS[arm]
    config = dict(arm=arm, seed=seed, recipe=recipe, width=width, layers=layers, heads=heads,
                epochs=40, effective_batch=256, micro_size=128, oom_fallback_micro=64,
                lr=3e-4, weight_decay=.01, betas=[.9, .999], eps=1e-8,
                warmup_fraction=.05, clip=1., dtype='float32', dropout=0.,
                initialization='from scratch', sampling='natural array pipeline',
                suit_plan='SeedSequence([seed, epoch, 1]); one permutation per effective batch',
                shuffle_plan='SeedSequence([seed, epoch, 0]); eight-match array grouping',
                dataset_manifest_sha256=MANIFEST_SHA, class_weights_sha256=WEIGHTS_SHA,
                feature_schema='ordered-actions-86-decline-v2' if recipe == 'new' else 'ordered-actions-85-v1')
    if profile == 'dropout010':
        config.update(profile=profile, protocol='v6-reg-dropout010-v1', dropout=.1,
                      block_dropout=.1, riichi_head_dropout=.1, early_stopping=False)
    return config


def training_output(arm, seed, profile='original'):
    # Validate profile/capacity before computing a path; no directory is created.
    run_config(arm, seed, profile)
    if profile == 'dropout010':
        return OUTPUT_ROOT / 'regularization_20261031' / f'{arm}_dropout010_{seed}'
    return OUTPUT_ROOT / f'{arm}_{seed}'
