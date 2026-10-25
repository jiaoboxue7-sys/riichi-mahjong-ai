"""Confirm short-step throughput with warmup and alternating implementation order.

Adds 60 temporary optimizer updates per pipeline/device; combined with the first
72-step profile, 132 updates per pipeline/device, under the 200-step ceiling.
"""
from functools import partial
import argparse
import gc
import itertools
import json
import statistics
from pathlib import Path

import numpy as np
import torch
import benchmark_tenhou_pipeline as benchmark

from benchmark_tenhou_pipeline import (CHECKPOINT, OUT, ROOT, legacy_module, process_memory,
                                      save, timing, update)
from dump_predictions import class_weights
from full_policy import FullPolicyAgent
from tenhou_pipeline import ShardCache, array_batches
from train_tenhou_imitation import permute_suits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    benchmark.OUT = args.output_dir
    benchmark.OUT.mkdir(parents=True, exist_ok=True)
    if (benchmark.OUT/'step_benchmark_confirm.json').exists():
        parser.error('Result exists; choose a fresh --output-dir before any optimizer updates')
    torch.set_num_threads(10)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((ROOT/'dataset_manifest.json').read_text('utf-8'))
    records = [r for r in manifest['games'] if r['split'] == 'train']
    weights = class_weights(records)
    legacy = legacy_module()
    warm_batch = next(legacy.batches(ROOT, records))
    result = {'warmup': '3 forward/backward passes, no optimizer updates, before each timed repeat',
              'order': 'legacy,array; array,legacy; legacy,array', 'devices': {},
              'total_updates_including_exploratory_profile_per_pipeline_device': 132,
              'no_checkpoint_written': True, 'model': 'v4-B', 'threads': 10}
    for device in ('cpu', 'cuda'):
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        results = {'legacy': [], 'array': []}
        for repeat in range(3):
            names = ['legacy', 'array'][::1 if repeat % 2 == 0 else -1]
            for name in names:
                fn = legacy.batches if name == 'legacy' else partial(array_batches, cache=ShardCache(0))
                model = FullPolicyAgent(checkpoint=CHECKPOINT).model.to(device).train()
                dw = weights.to(device)
                warm = (tuple(x.to(device) for x in warm_batch[0]), warm_batch[1].to(device), warm_batch[2].to(device))
                for _ in range(3):
                    model.zero_grad(set_to_none=True)
                    logits, _ = model(*warm[0])
                    losses = torch.nn.functional.cross_entropy(logits, warm[1], reduction='none')
                    sw = dw[warm[2]]
                    ((losses*sw).sum()/sw.sum()).backward()
                model.zero_grad(set_to_none=True)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
                rng = np.random.default_rng(20261020)
                totals = torch.zeros(2, device=device, dtype=torch.float64)
                if device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                def run():
                    count = 0
                    for inputs, labels, kinds in itertools.islice(fn(ROOT, records, rng), 20):
                        inputs = permute_suits(inputs, rng.permutation(3).tolist())
                        batch = tuple(x.to(device) for x in inputs), labels.to(device), kinds.to(device)
                        losses, sw = update(model, optimizer, batch, dw)
                        if name == 'legacy':
                            float((losses*sw).sum()); float(sw.sum())
                        else:
                            totals[0] += (losses*sw).sum().double()
                            totals[1] += sw.sum().double()
                        count += len(labels)
                    totals.cpu()
                    return count
                count, elapsed = timing(run, device)
                results[name].append({'repeat': repeat, 'steps': 20, 'samples': count, 'seconds': elapsed,
                                      'samples_per_second': count/elapsed, 'process_memory': process_memory(),
                                      'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0})
                del optimizer, model, warm, logits, losses, sw
                gc.collect()
                if device == 'cuda':
                    torch.cuda.empty_cache()
        result['devices'][device] = {
            name: {'runs': runs, 'median_seconds': statistics.median(r['seconds'] for r in runs),
                   'range_seconds': [min(r['seconds'] for r in runs), max(r['seconds'] for r in runs)]}
            for name, runs in results.items()}
        print(device, json.dumps({k: v['median_seconds'] for k, v in result['devices'][device].items()}), flush=True)
    save('step_benchmark_confirm.json', result)


if __name__ == '__main__':
    main()
