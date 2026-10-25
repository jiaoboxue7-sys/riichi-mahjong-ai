"""Bounded engineering verification, never saves/trains a candidate checkpoint.

Each pipeline/device uses 60 timed temporary AdamW steps plus 12 fenced
profile steps (72 updates total). Full traversals perform no model updates.
"""
import argparse
import ctypes
from functools import partial
import gc
import importlib.util
import itertools
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from audit_v4_repair import memory
from dump_predictions import class_weights
from full_policy import FullPolicyAgent
from tenhou_pipeline import ShardCache, array_batches
from train_tenhou_imitation import permute_suits, score

ROOT = Path('tenhou_data_v2')
OUT = Path('v4_repair')
CHECKPOINT = Path('tenhou_imitation_v4_B/best.pth')


def legacy_module():
    spec = importlib.util.spec_from_file_location('frozen_v4_training', Path('v4_repair/original_sources/train_tenhou_imitation.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def process_memory():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
            (k, ctypes.c_size_t) for k in ('peak_working_set', 'working_set', 'quota_peak_paged',
                                          'quota_paged', 'quota_peak_nonpaged', 'quota_nonpaged',
                                          'pagefile', 'peak_pagefile')]
    value = Counters()
    value.cb = ctypes.sizeof(value)
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = ctypes.c_void_p
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not get(handle(), ctypes.byref(value), value.cb):
        raise ctypes.WinError()
    return {'peak_working_set_bytes_process_lifetime': value.peak_working_set,
            'current_working_set_bytes': value.working_set}


def sync(device):
    if str(device) == 'cuda':
        torch.cuda.synchronize()


def timing(function, device):
    sync(device)
    start = time.perf_counter()
    value = function()
    sync(device)
    return value, time.perf_counter()-start


def save(name, result):
    path = OUT/name
    if path.exists():
        raise ValueError(f'Refusing to overwrite benchmark: {path}')
    path.write_text(json.dumps(result, indent=2), 'utf-8')


def equivalence(records, validation, weights, legacy):
    rng_a, rng_b = [np.random.default_rng(20261020) for _ in range(2)]
    count = steps = 0
    start = time.perf_counter()
    for a, b in zip(legacy.batches(ROOT, records, rng_a),
                    array_batches(ROOT, records, rng_b, cache=ShardCache(0)), strict=True):
        for x, y in zip((*a[0], *a[1:]), (*b[0], *b[1:]), strict=True):
            if not torch.equal(x, y):
                raise AssertionError('Full-training-split batch mismatch')
        pa, pb = rng_a.permutation(3).tolist(), rng_b.permutation(3).tolist()
        if pa != pb:
            raise AssertionError('Augmentation RNG diverged')
        for x, y in zip(permute_suits(a[0], pa), permute_suits(b[0], pb)):
            if not torch.equal(x, y):
                raise AssertionError('Augmented tensors mismatch')
        count += len(a[1])
        steps += 1
    result = {'full_train_samples': count, 'batches': steps, 'identical_tensors_order_rng_augmentation': True,
              'traversal_comparison_seconds': time.perf_counter()-start, 'validation': {}}
    for device in ('cpu', 'cuda'):
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        model = FullPolicyAgent(checkpoint=CHECKPOINT).model.to(device)
        old, old_time = timing(lambda: legacy.score(model, ROOT, validation, weights, torch.device(device)), device)
        new, new_time = timing(lambda: score(model, ROOT, validation, weights, torch.device(device),
                                             batch_fn=partial(array_batches, cache=ShardCache(0))), device)
        for key in ('samples', 'action_accuracy', 'by_kind'):
            if old[key] != new[key]:
                raise AssertionError(f'Validation changed: {key}')
        for key in ('nll', 'weighted_nll'):
            if abs(old[key]-new[key]) > 1e-6:
                raise AssertionError(f'Loss changed beyond predeclared absolute tolerance 1e-6: {key}')
        result['validation'][device] = {'legacy': old, 'array': new, 'atol': 1e-6,
                                        'legacy_seconds': old_time, 'array_seconds': new_time}
        del model
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
    result['process_memory'] = process_memory()
    save('equivalence.json', result)
    print('equivalence complete', flush=True)


def traverse(fn, records):
    rng = np.random.default_rng(20261020)
    count = batches = 0
    start = time.perf_counter()
    for inputs, labels, kinds in fn(ROOT, records, rng):
        count += len(labels)
        batches += 1
    seconds = time.perf_counter()-start
    return {'seconds': seconds, 'samples': count, 'batches': batches,
            'samples_per_second': count/seconds, 'batches_per_second': batches/seconds,
            'process_memory': process_memory()}


def traversal_benchmark(records, legacy):
    result = {'repeats': 3, 'threads': torch.get_num_threads(), 'seed': 20261020,
              'batch_size': 256, 'group_matches': 8, 'shuffle': 'original eight-match shuffle',
              'os_cache': 'uncontrolled; no cache flush; first application load is not disk-cold',
              'full_train': {'legacy': [], 'array_cache_disabled': []}}
    for repeat in range(3):
        # Alternate ordering so the same implementation does not always run first.
        pairs = [('legacy', legacy.batches), ('array_cache_disabled', partial(array_batches, cache=ShardCache(0)))]
        for name, fn in pairs[::1 if repeat % 2 == 0 else -1]:
            result['full_train'][name].append(traverse(fn, records))
            print(f'traversal repeat={repeat} {name}: {result["full_train"][name][-1]["seconds"]:.3f}s', flush=True)
    cache = ShardCache(128*1024**2)
    result['bounded_cache_64_match_subset'] = [traverse(partial(array_batches, cache=cache), records[:64]) for _ in range(3)]
    result['cache'] = {'budget_bytes': cache.max_bytes, 'retained_bytes': cache.bytes,
                       'hits': cache.hits, 'misses': cache.misses,
                       'scope': 'subset fits; speed must not be extrapolated to full library'}
    cache.clear()
    # Read-only metadata scan gives exact expanded raw-array memory, no preloading.
    raw_bytes = 0
    import zipfile
    for record in records:
        with zipfile.ZipFile(ROOT/'shards'/(record['id']+'.npz')) as archive:
            raw_bytes += sum(info.file_size for info in archive.infolist())
    result['raw_array_npy_bytes_including_headers'] = raw_bytes
    result['memory_at_end'] = memory()
    result['summary'] = {}
    for name, rows in result['full_train'].items():
        times = [r['seconds'] for r in rows]
        result['summary'][name] = {'median_seconds': statistics.median(times),
                                    'range_seconds': [min(times), max(times)]}
    save('traversal_benchmark.json', result)


def update(model, optimizer, batch, weights):
    inputs, labels, kinds = batch
    logits, _ = model(*inputs)
    losses = F.cross_entropy(logits, labels, reduction='none')
    sample_weights = weights[kinds]
    loss = (losses*sample_weights).sum()/sample_weights.sum()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    return losses.detach(), sample_weights


def steps_benchmark(records, weights, legacy):
    result = {'budget': 'per implementation/device: 60 timed steps + 12 fenced profile steps = 72; no checkpoints written',
              'batch_size': 256, 'model': 'v4-B 128x2', 'threads': torch.get_num_threads(),
              'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(), 'devices': {}}
    for device in ('cpu', 'cuda'):
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        device_result = {}
        for name, fn in [('legacy', legacy.batches), ('array', partial(array_batches, cache=ShardCache(0)))]:
            rows = []
            for repeat in range(3):
                model = FullPolicyAgent(checkpoint=CHECKPOINT).model.to(device).train()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
                dw = weights.to(device)
                if device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                rng = np.random.default_rng(20261020)
                totals = torch.zeros(2, device=device, dtype=torch.float64)
                def run():
                    samples = 0
                    for inputs, labels, kinds in itertools.islice(fn(ROOT, records, rng), 20):
                        inputs = permute_suits(inputs, rng.permutation(3).tolist())
                        batch = (tuple(x.to(device) for x in inputs), labels.to(device), kinds.to(device))
                        losses, sw = update(model, optimizer, batch, dw)
                        if name == 'legacy':
                            float((losses*sw).sum()); float(sw.sum())
                        else:
                            totals[0] += (losses*sw).sum().double()
                            totals[1] += sw.sum().double()
                        samples += len(labels)
                    totals.cpu()
                    return samples
                samples, seconds = timing(run, device)
                rows.append({'steps': 20, 'samples': samples, 'seconds': seconds,
                             'samples_per_second': samples/seconds,
                             'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0,
                             'process_memory': process_memory()})
                del optimizer, model
                gc.collect()
                if device == 'cuda':
                    torch.cuda.empty_cache()
            profile = dict(batch_wait=0., augmentation=0., transfer=0., update=0., metrics=0.)
            model = FullPolicyAgent(checkpoint=CHECKPOINT).model.to(device).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
            dw = weights.to(device)
            rng = np.random.default_rng(20261020)
            iterator = fn(ROOT, records, rng)
            for _ in range(12):
                batch, elapsed = timing(lambda: next(iterator), device)
                profile['batch_wait'] += elapsed
                (inputs, labels, kinds) = batch
                inputs, elapsed = timing(lambda: permute_suits(inputs, rng.permutation(3).tolist()), device)
                profile['augmentation'] += elapsed
                batch, elapsed = timing(lambda: (tuple(x.to(device) for x in inputs), labels.to(device), kinds.to(device)), device)
                profile['transfer'] += elapsed
                (losses, sw), elapsed = timing(lambda: update(model, optimizer, batch, dw), device)
                profile['update'] += elapsed
                _, elapsed = timing(lambda: (float((losses*sw).sum()), float(sw.sum())), device)
                profile['metrics'] += elapsed
            device_result[name] = {'runs': rows, 'median_seconds': statistics.median([r['seconds'] for r in rows]),
                                   'profile_12_steps_seconds': profile,
                                   'profile_note': 'explicit fences isolate stages; not representative asynchronous overlap; metrics measured with legacy sync for both'}
            print(f'{device} {name}: median {device_result[name]["median_seconds"]:.3f}s/20 steps', flush=True)
            del model, optimizer, iterator
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
        result['devices'][device] = device_result
    save('step_benchmark.json', result)


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['equivalence', 'traversal', 'steps'], required=True)
    p.add_argument('--output-dir', type=Path, default=OUT)
    args = p.parse_args()
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    output = {'equivalence': 'equivalence.json', 'traversal': 'traversal_benchmark.json', 'steps': 'step_benchmark.json'}[args.stage]
    if (OUT/output).exists():
        p.error('Result already exists; choose a fresh --output-dir before any benchmark updates')
    torch.set_num_threads(10)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261020)
    manifest = json.loads((ROOT/'dataset_manifest.json').read_text('utf-8'))
    train = [r for r in manifest['games'] if r['split'] == 'train']
    validation = [r for r in manifest['games'] if r['split'] == 'validation']
    weights = class_weights(train)
    legacy = legacy_module()
    if args.stage == 'equivalence':
        equivalence(train, validation, weights, legacy)
    elif args.stage == 'traversal':
        traversal_benchmark(train, legacy)
    else:
        steps_benchmark(train, weights, legacy)


if __name__ == '__main__':
    main()
