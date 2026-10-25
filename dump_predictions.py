"""Score one checkpoint on one split and write per-sample predictions.

The .npz is the input to compare_runs.py: it makes paired McNemar / bootstrap
comparisons possible without re-running either model.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from full_policy import FullPolicyAgent, KINDS
from train_tenhou_imitation import resolve_device, score, write_predictions
from v4_statistics import write_identified


def class_weights(train_records):
    counts = Counter()
    for record in train_records:
        counts.update(record['label_counts'])
    maximum = max(counts.values())
    return torch.tensor([min(5., (maximum/max(1, counts[k]))**.5) for k in KINDS])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('tenhou_data_v2'))
    p.add_argument('--split', choices=['validation', 'test'], required=True,
                   help='explicit split required; never scores test by default')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0, help='score only the first N matches (smoke test)')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=10)
    args = p.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        p.error('Output exists; choose a new output file')

    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.data/'dataset_manifest.json').read_text(encoding='utf-8'))
    records = [r for r in manifest['games'] if r['split'] == args.split]
    train = [r for r in manifest['games'] if r['split'] == 'train']
    if args.limit:
        records = records[:args.limit]
    weights = class_weights(train)
    model = FullPolicyAgent(checkpoint=args.checkpoint).model.to(device)
    scored = score(model, args.data, records, weights, device, collect=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_identified(args.output, scored, args.data, records, args.checkpoint, args.split, weights)
    summary = {k: v for k, v in scored.items() if k != 'predictions'}
    summary.update({'checkpoint': str(args.checkpoint), 'split': args.split,
                    'matches': len(records), 'predictions': str(args.output),
                    'data': str(args.data), 'device': str(device)})
    args.output.with_suffix('.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('samples', 'action_accuracy', 'nll', 'weighted_nll')}), flush=True)
    for kind, stats in summary['by_kind'].items():
        print(f'  {kind:<14} support={stats["support"]:>6} '
              f'exact={stats["exact_action_accuracy"]:.4f} '
              f'kind_recall={stats["kind_recall"]:.4f} predicted={stats["predicted"]}', flush=True)


if __name__ == '__main__':
    main()
