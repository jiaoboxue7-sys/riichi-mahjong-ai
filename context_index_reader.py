"""Validated, bounded-cache readers for prepared training-only A/B indices.

Only reads saved data. No model, optimizer, checkpoint writing or training.
Each batch is gathered by source game, including duplicate rows in arm B.
Time is linear in emitted feature bytes plus cache-miss NPZ decompression;
memory is the configured cache plus one batch and its referenced raw shards.
"""
from pathlib import Path
import hashlib

import numpy as np
import torch

import prepare_context_sampling as prep
from tenhou_pipeline import ShardCache


def integer_vector(array, name, positive=False):
    array = np.asarray(array)
    prep.require(array.ndim == 1 and array.dtype.kind in 'iu' and array.size > 0,
                 f'{name} must be a nonempty integer vector')
    prep.require(bool((array >= (1 if positive else 0)).all()), f'Invalid {name}')
    return array.astype(np.int64)


def indexed_batches(root, records, indices, batch_sizes, cache=None, identities=False):
    """Yield the original (inputs, labels, kinds) interface in saved slot order."""
    records = list(records)
    prep.require(bool(records) and all(r.get('split') == 'train' for r in records), 'Only training records are allowed')
    prep.require(len({r['id'] for r in records}) == len(records), 'Duplicate training game')
    offsets = np.r_[0, np.cumsum([r['samples'] for r in records])]
    prep.require(bool((np.diff(offsets) > 0).all()), 'Empty training game')
    indices = integer_vector(indices, 'indices')
    sizes = integer_vector(batch_sizes, 'batch_sizes', positive=True)
    prep.require(sizes.sum() == len(indices) and indices.max() < offsets[-1], 'Index range or batch coverage mismatch')
    cache = cache if cache is not None else ShardCache(0)
    position = 0
    for size in sizes:
        selected = indices[position:position+size]
        position += size
        source = np.searchsorted(offsets[1:], selected, side='right')
        local = selected-offsets[source]
        tiles = np.empty((size, 34, 20), dtype=np.float32)
        state = np.empty((size, 32), dtype=np.float32)
        labels = np.empty(size, dtype=np.int64)
        kinds = np.empty(size, dtype=np.int64)
        counts = np.empty(size, dtype=np.int64)
        groups = []
        for sid in np.unique(source):
            data = cache.get(root, records[sid])
            prep.require(len(data['labels']) == records[sid]['samples'], 'Source game count changed')
            destinations = np.flatnonzero(source == sid)
            rows = local[destinations]
            tiles[destinations] = data['tiles'][rows]
            state[destinations] = data['global_state'][rows]
            labels[destinations] = data['labels'][rows]
            kinds[destinations] = data['kinds'][rows]
            counts[destinations] = np.diff(data['offsets'])[rows]
            groups.append((data, destinations, rows))
        width = int(counts.max())
        actions = np.zeros((size, width, 85), dtype=np.float32)
        mask = np.arange(width)[None, :] < counts[:, None]
        for data, destinations, rows in groups:
            destination_rows, destination_columns = np.nonzero(mask[destinations])
            source_rows = data['offsets'][rows][destination_rows] + destination_columns
            actions[destinations[destination_rows], destination_columns] = data['actions'][source_rows]
        result = (tuple(torch.from_numpy(x) for x in (tiles, state, actions, mask)),
                  torch.from_numpy(labels), torch.from_numpy(kinds))
        if identities:
            yield (*result, [(records[sid]['id'], int(row)) for sid, row in zip(source, local)])
        else:
            yield result


class ContextIndexPlan:
    def __init__(self, labels, plan, data=None):
        self.labels = Path(labels).resolve()
        self.root = Path(plan).resolve()
        self.protocol_path = self.root/'protocol.json'
        self.protocol_hash = prep.sha(self.protocol_path)
        self.protocol = prep.read_json(self.protocol_path)
        p = self.protocol
        prep.require(p.get('schema') == 'context-sampling-ab-plan-v1' and p.get('completed'), 'Incomplete index plan')
        prep.require(prep.sha(self.labels/'manifest.json') == p['labels_manifest_sha256'], 'Labels/plan identity mismatch')
        self.labels_hash = p['labels_manifest_sha256']
        self.manifest, self.kinds, self.flags, self.dates, self.offsets, self.date_names = prep.load_index(self.labels)
        self.data = Path(self.manifest['source_data']).resolve()
        prep.require(data is None or self.data == Path(data).resolve(), 'Requested data path differs from plan')
        prep.require(p['source_manifest_sha256'] == self.manifest['source_manifest_sha256'], 'Plan corpus differs')
        _, self.records = prep.training_records(self.data)
        mapping = [dict(game_id=r['id'], start=int(self.offsets[i]), end=int(self.offsets[i+1]))
                   for i, r in enumerate(self.records)]
        prep.require(mapping == p['sample_mapping'], 'Global ID / game / local-decision mapping changed')
        self.rows = {}
        for row in p['dry_run_audits']:
            key = (row['seed'], row['epoch'])
            prep.require(key not in self.rows, 'Duplicate index schedule')
            self.rows[key] = row
        expected = {(seed, epoch) for seed in p['seeds'] for epoch in range(1, p['epochs']+1)}
        prep.require(set(self.rows) == expected, 'Incomplete seed/epoch coverage')
        self.common_updates = min(sum(self.rows[seed, epoch]['steps'] for epoch in range(1, p['epochs']+1))
                                  for seed in p['seeds'])
        prep.require(self.common_updates > 0, 'Empty update budget')
        self._loaded_key, self._loaded = None, None

    def assert_unchanged(self):
        prep.require(prep.sha(self.protocol_path) == self.protocol_hash, 'Index protocol changed while reading')
        prep.require(prep.sha(self.labels/'manifest.json') == self.labels_hash, 'Labels manifest changed while reading')
        prep.require(prep.sha(self.data/'dataset_manifest.json') == self.protocol['source_manifest_sha256'], 'Corpus manifest changed')

    def schedule(self, seed, epoch):
        key = (seed, epoch)
        prep.require(key in self.rows, 'Seed/epoch not registered in plan')
        if self._loaded_key == key:
            return self._loaded
        row = self.rows[key]
        name = row.get('index_file', '')
        prep.require(bool(name) and Path(name).name == name, 'Missing/unsafe saved index file')
        path = self.root/name
        prep.require(prep.sha(path) == row['index_sha256'], 'Index file hash mismatch')
        with np.load(path, allow_pickle=False) as saved:
            arrays = {k: saved[k] for k in ('A', 'B', 'batch_sizes', 'suit_permutations')}
        n = len(self.kinds)
        for arm in ('A', 'B'):
            a = integer_vector(arrays[arm], arm)
            prep.require(len(a) == n and a.max() < n, 'Invalid arm decision identities')
            arrays[arm] = a
            counts = np.bincount(a, minlength=n)
            prep.require((counts == 1).all() if arm == 'A' else counts.max() <= self.protocol['max_individual_repeats_per_epoch'],
                         'Arm coverage/repetition cap violated')
            prep.require(prep.schedule_audit(a, self.kinds, self.flags) == row[arm], 'Saved exposure audit differs from actual indices')
        sizes = integer_vector(arrays['batch_sizes'], 'batch_sizes', positive=True)
        prep.require(len(sizes) == row['steps'] and sizes.sum() == n
                     and sizes.max() <= self.protocol['batch_size'], 'Batch boundaries changed')
        suits = arrays['suit_permutations']
        prep.require(suits.dtype.kind in 'iu' and suits.shape == (len(sizes), 3)
                     and np.array_equal(np.sort(suits, axis=1), np.tile([0, 1, 2], (len(sizes), 1))), 'Invalid suit permutations')
        for name, field in (('batch_sizes', 'common_batch_sizes_sha256'),
                            ('suit_permutations', 'common_suit_permutations_sha256')):
            prep.require(hashlib.sha256(arrays[name].tobytes()).hexdigest() == row[field], 'Common batch/augmentation hash changed')
        prep.require(np.array_equal(self.kinds[arrays['A']], self.kinds[arrays['B']]), 'Per-slot action class differs')
        prep.require(np.array_equal(self.dates[arrays['A']], self.dates[arrays['B']]), 'Per-slot source date differs')
        arrays['batch_sizes'] = sizes
        for a in arrays.values():
            a.flags.writeable = False
        self._loaded_key, self._loaded = key, arrays
        return arrays

    def raw_batches(self, seed, epoch, arm, cache=None, max_batches=None, identities=False):
        prep.require(arm in ('A', 'B'), 'Unknown arm; choose A or B')
        schedule = self.schedule(seed, epoch)
        sizes = schedule['batch_sizes']
        if max_batches is not None:
            prep.require(max_batches >= 1, 'max_batches must be positive')
            sizes = sizes[:max_batches]
        limit = int(sizes.sum())
        batches = indexed_batches(self.data, self.records, schedule[arm][:limit], sizes, cache, identities)
        for i, batch in enumerate(batches):
            yield batch, schedule['suit_permutations'][i]

    def epoch_budget(self, seed, epoch, total_updates=None):
        total_updates = self.common_updates if total_updates is None else total_updates
        prep.require(total_updates == self.common_updates, 'Use the same registered minimum update budget for every seed/arm')
        preceding = sum(self.rows[seed, e]['steps'] for e in range(1, epoch))
        return max(0, min(self.rows[seed, epoch]['steps'], total_updates-preceding))
