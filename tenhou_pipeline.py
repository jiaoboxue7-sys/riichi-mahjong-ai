"""Validated array batches with identical eight-match shuffle and RNG consumption.

The cache stores raw arrays, never padded full-dataset tensors. It is bounded,
process-local, keyed by root/schema/file identity and expected content hash.
"""
from collections import OrderedDict
import gc
import hashlib
from pathlib import Path
import warnings

import numpy as np
import torch

ENCODING = 'tenhou-observable-decisions-v1'


def validate_shard(data):
    required = {'tiles', 'global_state', 'actions', 'offsets', 'labels', 'kinds'}
    if not required.issubset(data):
        raise ValueError('Missing shard fields')
    n = len(data['labels'])
    offsets = data['offsets']
    if data['tiles'].shape != (n, 34, 20) or data['global_state'].shape != (n, 32):
        raise ValueError('Invalid state shapes')
    if data['actions'].ndim != 2 or data['actions'].shape[1] != 85:
        raise ValueError('Invalid candidate feature schema')
    if (offsets.dtype.kind not in 'iu' or offsets.shape != (n+1,) or offsets[0] != 0
            or offsets[-1] != len(data['actions']) or (np.diff(offsets) <= 0).any()):
        raise ValueError('Invalid offsets or empty candidate list')
    labels, kinds = data['labels'], data['kinds']
    if (labels.dtype.kind not in 'iu' or labels.shape != (n,)
            or ((labels < 0) | (labels >= np.diff(offsets))).any()):
        raise ValueError('Label outside candidate list')
    if kinds.dtype.kind not in 'iu' or kinds.shape != (n,) or ((kinds < 0) | (kinds >= 12)).any():
        raise ValueError('Invalid kinds')
    for key in ('tiles', 'global_state', 'actions'):
        if not np.isfinite(data[key]).all():
            raise ValueError(f'Nonfinite {key}')
    if n and not np.array_equal(data['actions'][offsets[:-1]+labels, :12].argmax(-1), kinds):
        raise ValueError('Kind disagrees with labelled candidate')


class ShardCache:
    def __init__(self, max_bytes=512 * 1024**2):
        if max_bytes < 0:
            raise ValueError('Cache budget must be nonnegative')
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = 0

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def get(self, root, record):
        path = (Path(root)/'shards'/(record['id']+'.npz')).resolve()
        stat = path.stat()
        key = (ENCODING, str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
               record.get('shard_sha256'))
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        self.misses += 1
        blob = path.read_bytes()
        if record.get('shard_sha256') and hashlib.sha256(blob).hexdigest() != record['shard_sha256']:
            raise ValueError(f'Shard checksum mismatch: {path}')
        import io
        with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        validate_shard(data)
        for array in data.values():
            array.flags.writeable = False
        size = sum(x.nbytes for x in data.values())
        if size <= self.max_bytes:
            while self.entries and self.bytes + size > self.max_bytes:
                _, old = self.entries.popitem(last=False)
                self.bytes -= sum(x.nbytes for x in old.values())
            self.entries[key] = data
            self.bytes += size
        return data


def _with_memory_retry(operation, cache, description):
    """Retry a non-random, not-yet-emitted operation once without the cache."""
    try:
        return operation()
    except MemoryError:
        # Leave the except block before retrying so its traceback no longer
        # retains partially constructed arrays. The active eight shards stay
        # alive; only optional cached shards can be released here.
        cache.clear()
        cache.max_bytes = 0
    gc.collect()
    warnings.warn(f'CPU memory allocation failed while {description}; '
                  'cleared and disabled shard cache, retrying the same data once. '
                  'Check available system memory and Windows page-file capacity.',
                  RuntimeWarning, stacklevel=2)
    try:
        return operation()
    except MemoryError as exc:
        raise MemoryError(f'CPU memory exhausted while {description}, even with shard cache disabled. '
                          'Free system memory or increase Windows page-file capacity before restarting. '
                          'No samples were skipped; GPU micro-size does not control this allocation.') from exc


def _collate_array_batch(arrays, offsets, indices):
    """Allocate one CPU batch; no RNG consumption or externally visible mutation."""
    source = np.searchsorted(offsets[1:], indices, side='right')
    local = indices-offsets[source]
    n = len(indices)
    tiles = np.empty((n, 34, 20), dtype=np.float32)
    state = np.empty((n, 32), dtype=np.float32)
    labels = np.empty(n, dtype=np.int64)
    kinds = np.empty(n, dtype=np.int64)
    counts = np.empty(n, dtype=np.int64)
    for sid, data in enumerate(arrays):
        positions = np.flatnonzero(source == sid)
        if not len(positions):
            continue
        rows = local[positions]
        tiles[positions] = data['tiles'][rows]
        state[positions] = data['global_state'][rows]
        labels[positions] = data['labels'][rows]
        kinds[positions] = data['kinds'][rows]
        counts[positions] = np.diff(data['offsets'])[rows]
    width = int(counts.max())
    actions = np.zeros((n, width, 85), dtype=np.float32)
    mask = np.arange(width)[None, :] < counts[:, None]
    for sid, data in enumerate(arrays):
        positions = np.flatnonzero(source == sid)
        if not len(positions):
            continue
        rows = local[positions]
        starts = data['offsets'][rows]
        valid = mask[positions]
        dest_rows, dest_cols = np.nonzero(valid)
        actions[positions[dest_rows], dest_cols] = data['actions'][starts[dest_rows]+dest_cols]
    inputs = tuple(torch.from_numpy(x) for x in (tiles, state, actions, mask))
    return (inputs, torch.from_numpy(labels), torch.from_numpy(kinds)), source, local


def array_batches(root, records, rng=None, batch_size=256, cache=None, identities=False):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    records = list(records)
    if not records:
        raise ValueError('Empty split')
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Duplicate match ID')
    cache = cache if cache is not None else ShardCache(0)
    emitted = False
    if rng is not None:
        rng.shuffle(records)
    for group_start in range(0, len(records), 8):
        group = records[group_start:group_start+8]
        arrays = [_with_memory_retry(lambda: cache.get(root, r), cache,
                                     f'loading shard {r["id"]}') for r in group]
        lengths = np.array([len(d['labels']) for d in arrays])
        if not lengths.sum():
            continue
        offsets = np.concatenate(([0], lengths.cumsum()))
        order = np.arange(offsets[-1])
        if rng is not None:
            # Generator.shuffle consumes the same sequence for list and 1-D ndarray.
            rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            indices = order[start:start+batch_size]
            result, source, local = _with_memory_retry(
                lambda: _collate_array_batch(arrays, offsets, indices), cache, 'assembling CPU batch')
            emitted = True
            if identities:
                yield (*result, [(group[s]['id'], int(i)) for s, i in zip(source, local)])
            else:
                yield result
    if not emitted:
        raise ValueError('No samples in split')


def available_memory_bytes():
    """Physical memory currently available to the OS, or None when unknown.

    Uses the Windows GlobalMemoryStatusEx API through ctypes so no third-party
    dependency is required. ``dwMemoryLoad`` reports the busy percentage; the
    available figure is an OS snapshot and can change between this call and a
    later allocation, which is why preload keeps a safety factor.
    """
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_uint32), ('dwMemoryLoad', ctypes.c_uint32),
                    ('ullTotalPhys', ctypes.c_uint64), ('ullAvailPhys', ctypes.c_uint64),
                    ('ullTotalPageFile', ctypes.c_uint64), ('ullAvailPageFile', ctypes.c_uint64),
                    ('ullTotalVirtual', ctypes.c_uint64), ('ullAvailVirtual', ctypes.c_uint64),
                    ('ullAvailExtendedVirtual', ctypes.c_uint64)]

    try:
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullAvailPhys
    except Exception:
        return None


def estimate_shard_bytes(root, records):
    """Exact raw float16 array bytes without materialising tiles/actions.

    Only ``offsets`` and ``labels`` are read from each shard; the npz loader
    decompresses just those small members. Returns a dict of components plus the
    total, so the budget check can be reported transparently.
    """
    total_tiles = total_state = total_actions = 0
    total_labels = total_kinds = total_offsets = 0
    samples = 0
    for record in records:
        path = (Path(root)/'shards'/(record['id']+'.npz')).resolve()
        with np.load(path, allow_pickle=False) as archive:
            offsets = archive['offsets']
            labels = archive['labels']
            n = len(labels)
            samples += n
            total_tiles += n * 34 * 20 * 2
            total_state += n * 32 * 2
            total_actions += int(offsets[-1]) * 85 * 2
            total_labels += n * 2
            total_kinds += n * 1
            total_offsets += (n + 1) * 8
    components = {'tiles': total_tiles, 'global_state': total_state, 'actions': total_actions,
                  'labels': total_labels, 'kinds': total_kinds, 'offsets': total_offsets}
    return {'samples': samples, 'components': components, 'total_bytes': sum(components.values())}


def preload_train_validation(root, records, cache, safety_factor=1.5):
    """Explicit, budget-checked whole-dataset preload of train+validation only.

    Refuses before allocating when the required raw bytes times ``safety_factor``
    exceed currently available physical memory. Never loads test or gold shards.
    Returns a dict describing what happened (mode, bytes, available, decision).
    """
    if safety_factor <= 0:
        raise ValueError('safety_factor must be positive')
    estimate = estimate_shard_bytes(root, records)
    available = available_memory_bytes()
    decision = 'loaded'
    reason = None
    if available is None:
        decision = 'refused'
        reason = 'available memory unknown on this platform; use bounded --cache-mib instead'
    elif estimate['total_bytes'] * safety_factor > available:
        decision = 'refused'
        reason = (f'required {estimate["total_bytes"]} bytes * {safety_factor} safety '
                  f'exceeds available {available} bytes')
    if decision == 'loaded':
        cache.max_bytes = estimate['total_bytes']
        for record in records:
            cache.get(root, record)
    return {'mode': 'preload' if decision == 'loaded' else 'refused',
            'decision': decision, 'reason': reason,
            'required_bytes': estimate['total_bytes'],
            'samples': estimate['samples'], 'shards': len(records),
            'available_bytes': available, 'safety_factor': safety_factor,
            'components': estimate['components'],
            'cache_bytes': cache.bytes, 'cache_entries': len(cache.entries)}
