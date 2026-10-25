"""Paired comparison of two runs on the same split, from their prediction dumps.

Reads predictions_<split>.npz written by train_tenhou_imitation.py / dump_predictions.py
and reports: accuracy difference with a paired bootstrap interval, an exact McNemar
test on discordant samples, the weighted-NLL difference, and a per-kind breakdown.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

from full_policy import KINDS


def class_weights(train_records):
    counts = Counter()
    for record in train_records:
        counts.update(record['label_counts'])
    maximum = max(counts.values())
    return np.array([min(5., (maximum/max(1, counts[k]))**.5) for k in KINDS], dtype=np.float64)


def load(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar on the discordant counts b and c."""
    if not isinstance(b, int) or not isinstance(c, int) or min(b, c) < 0:
        raise ValueError('McNemar counts must be nonnegative integers')
    n = b + c
    if n == 0:
        return {'b': b, 'c': c, 'n': 0, 'p_value': 1.0}
    # Exact integer arithmetic: 2**n overflows float for n above ~1000.
    tail = Fraction(sum(math.comb(n, k) for k in range(0, min(b, c) + 1)), 2 ** n)
    return {'b': b, 'c': c, 'n': n, 'p_value': min(1.0, float(2 * tail))}


def bootstrap_diff(values, seed=20261021, repeats=5000, chunk=250):
    """Bootstrap the mean of a per-sample difference array in bounded memory."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(repeats, dtype=np.float64)
    for start in range(0, repeats, chunk):
        stop = min(repeats, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[idx].mean(axis=1)
    return {'mean': float(values.mean()),
            'ci95': np.quantile(means, [0.025, 0.975]).tolist(),
            'repeats': repeats, 'seed': seed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a', type=Path, required=True, help='run directory (baseline)')
    p.add_argument('--b', type=Path, required=True, help='run directory (candidate)')
    p.add_argument('--split', choices=['validation', 'test'], default='test')
    p.add_argument('--data', type=Path, default=Path('tenhou_data_v2'))
    p.add_argument('--output', type=Path)
    p.add_argument('--repeats', type=int, default=5000)
    p.add_argument('--legacy-unverified', action='store_true',
                   help='historical sample bootstrap only; does not verify sample identity')
    args = p.parse_args()
    if args.repeats < 1:
        p.error('repeats must be positive')

    def dump_path(run):
        direct = run if run.suffix == '.npz' else run/('predictions_%s.npz' % args.split)
        if not direct.exists():
            raise SystemExit(f'missing {direct}; run dump_predictions.py or --dump-predictions first')
        return direct

    a, b = load(dump_path(args.a)), load(dump_path(args.b))
    if args.output and args.output.exists():
        raise SystemExit('Output exists; choose a new output file')
    if not args.legacy_unverified:
        from v4_statistics import compare, validate_manifest_coverage
        validate_manifest_coverage(a, args.data, args.split)
        validate_manifest_coverage(b, args.data, args.split)
        result = compare(a, b, repeats=args.repeats)
        if result['a']['split'] != args.split:
            raise SystemExit('Requested split differs from prediction split')
        if args.output:
            args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result['game_cluster'], indent=2))
        return
    if len(a['exact']) != len(b['exact']):
        raise SystemExit(f'sample counts differ: {len(a["exact"])} vs {len(b["exact"])}')
    if not np.array_equal(a['kind'], b['kind']):
        raise SystemExit('sample alignment differs: the two dumps cover different records')

    manifest = json.loads((args.data/'dataset_manifest.json').read_text(encoding='utf-8'))
    weights = class_weights([r for r in manifest['games'] if r['split'] == 'train'])
    w = weights[a['kind']]

    exact_a, exact_b = a['exact'].astype(bool), b['exact'].astype(bool)
    n = len(exact_a)
    acc_a, acc_b = exact_a.mean(), exact_b.mean()
    diff = exact_b.astype(np.float64) - exact_a.astype(np.float64)
    accuracy = {'a': float(acc_a), 'b': float(acc_b), 'difference': float(acc_b - acc_a),
                'samples': int(n), 'bootstrap': bootstrap_diff(diff, repeats=args.repeats),
                'mcnemar': mcnemar_exact(int((exact_a & ~exact_b).sum()),
                                         int((~exact_a & exact_b).sum()))}

    loss_a, loss_b = a['loss'].astype(np.float64), b['loss'].astype(np.float64)
    wdiff = loss_b*w - loss_a*w
    weighted = {'a': float((loss_a*w).sum()/w.sum()), 'b': float((loss_b*w).sum()/w.sum()),
                'difference': float((loss_b*w).mean()/w.mean() - (loss_a*w).mean()/w.mean()),
                'nll_a': float(loss_a.mean()), 'nll_b': float(loss_b.mean()),
                'bootstrap': bootstrap_diff(wdiff/(w.mean()), repeats=args.repeats)}

    by_kind = {}
    for index, kind in enumerate(KINDS):
        mask = a['kind'] == index
        if not mask.any():
            continue
        by_kind[kind] = {'support': int(mask.sum()),
                         'a_exact': float(exact_a[mask].mean()),
                         'b_exact': float(exact_b[mask].mean()),
                         'difference': float(exact_b[mask].mean() - exact_a[mask].mean()),
                         'a_loss': float(loss_a[mask].mean()),
                         'b_loss': float(loss_b[mask].mean())}

    result = {'identity_verified': False, 'method': 'historical per-action bootstrap; descriptive only',
              'split': args.split, 'a': str(args.a), 'b': str(args.b),
              'accuracy': accuracy, 'weighted_nll': weighted,
              'by_kind': by_kind,
              'verdict': ('b better' if accuracy['bootstrap']['ci95'][0] > 0 else
                          'a better' if accuracy['bootstrap']['ci95'][1] < 0 else
                          'interval covers zero')}
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text, encoding='utf-8')

    interval = accuracy['bootstrap']['ci95']
    print(f'split={args.split} samples={n}')
    print(f'accuracy  A={acc_a:.4%}  B={acc_b:.4%}  diff={100*(acc_b-acc_a):+.2f} pp '
          f'95%CI=[{100*interval[0]:+.2f}, {100*interval[1]:+.2f}]')
    print(f'McNemar   b={accuracy["mcnemar"]["b"]} c={accuracy["mcnemar"]["c"]} '
          f'p={accuracy["mcnemar"]["p_value"]:.3g}')
    print(f'weighted NLL  A={weighted["a"]:.4f}  B={weighted["b"]:.4f} '
          f'diff={weighted["difference"]:+.4f} '
          f'95%CI=[{weighted["bootstrap"]["ci95"][0]:+.4f}, {weighted["bootstrap"]["ci95"][1]:+.4f}]')
    print(f'{"kind":<14}{"support":>8}{"A":>9}{"B":>9}{"diff pp":>9}')
    for kind, row in by_kind.items():
        print(f'{kind:<14}{row["support"]:>8}{row["a_exact"]:>9.4f}{row["b_exact"]:>9.4f}'
              f'{100*row["difference"]:>+9.2f}')
    print(f'verdict: {result["verdict"]}')


if __name__ == '__main__':
    main()
