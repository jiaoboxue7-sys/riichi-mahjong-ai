"""Three real-data updates per pipeline/device on disposable B model copies."""
import copy
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import benchmark_tenhou_pipeline as benchmark

from benchmark_tenhou_pipeline import CHECKPOINT, ROOT, legacy_module, save
from dump_predictions import class_weights
from full_policy import FullPolicyAgent
from tenhou_pipeline import ShardCache, array_batches
from train_tenhou_imitation import permute_suits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('v4_repair'))
    args = parser.parse_args()
    benchmark.OUT = args.output_dir
    benchmark.OUT.mkdir(parents=True, exist_ok=True)
    if (benchmark.OUT/'real_update_equivalence.json').exists():
        parser.error('Result exists; choose a fresh --output-dir before any optimizer updates')
    torch.set_num_threads(10)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((ROOT/'dataset_manifest.json').read_text('utf-8'))
    records = [r for r in manifest['games'] if r['split'] == 'train']
    weights = class_weights(records)
    legacy = legacy_module()
    result = {'steps_per_pipeline_device': 3, 'cumulative_with_benchmarks': 135,
              'atol': 0, 'no_saved_weights': True, 'devices': {}}
    for device in ('cpu', 'cuda'):
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        a = FullPolicyAgent(checkpoint=CHECKPOINT).model.to(device).train()
        b = copy.deepcopy(a)
        optimizers = [torch.optim.AdamW(m.parameters(), lr=.0003, weight_decay=.01) for m in (a, b)]
        ra, rb = [np.random.default_rng(20261020) for _ in range(2)]
        old = legacy.batches(ROOT, records, ra)
        new = array_batches(ROOT, records, rb, cache=ShardCache(0))
        weights_device = weights.to(device)
        losses_seen = []
        for ba, bb in itertools.islice(zip(old, new, strict=True), 3):
            loss_values = []
            for model, optimizer, batch, rng in zip((a, b), optimizers, (ba, bb), (ra, rb)):
                inputs = permute_suits(batch[0], rng.permutation(3).tolist())
                inputs = tuple(x.to(device) for x in inputs)
                labels, kinds = batch[1].to(device), batch[2].to(device)
                logits, _ = model(*inputs)
                sw = weights_device[kinds]
                loss = (torch.nn.functional.cross_entropy(logits, labels, reduction='none')*sw).sum()/sw.sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                loss_values.append(float(loss.detach()))
            if loss_values[0] != loss_values[1]:
                raise AssertionError('Loss mismatch')
            for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
                if pa.grad is not None and not torch.equal(pa.grad, pb.grad):
                    raise AssertionError('Gradient mismatch')
                if not torch.equal(pa, pb):
                    raise AssertionError('Updated parameter mismatch')
            losses_seen.append(loss_values)
        result['devices'][device] = {'identical_losses_gradients_parameters': True, 'losses': losses_seen}
    save('real_update_equivalence.json', result)


if __name__ == '__main__':
    main()
