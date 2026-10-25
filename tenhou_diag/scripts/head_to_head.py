"""Head-to-head complete-hanchan evaluation: old(192) vs new(2000) imitation models,
plus init and rule baseline, over fresh, non-consecutive seeds (avoids the RiichiEnv
adjacent-seed layout reuse documented in SEED_INDEPENDENCE_NOTE.md).

Each agent plays seat 0..3 against three fixed BaselineAgent(shanten) opponents.
Reports win rate, deal-in rate, mean rank, mean score, and paired old-vs-new
differences with per-seed cluster bootstrap.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from full_policy import FullPolicyAgent
from match_agents import BaselineAgent
from train_full_policy import evaluate


def seed_bootstrap_diff(a, b, metric, rng, n=10000):
    """Cluster bootstrap over seeds of (a - b) for metric in {rank, win_rate, deal_in_rate, score}."""
    def per_seed(report):
        rows = report['matches_detail']
        seeds = sorted({r['seed'] for r in rows})
        out = {}
        for s in seeds:
            rs = [r for r in rows if r['seed'] == s]
            if metric == 'rank':
                out[s] = float(np.mean([r['rank'] for r in rs]))
            elif metric == 'score':
                out[s] = float(np.mean([r['score'] for r in rs]))
            elif metric == 'win_rate':
                out[s] = float(sum(r['wins'] for r in rs) / sum(r['rounds'] for r in rs))
            elif metric == 'deal_in_rate':
                out[s] = float(sum(r['deal_ins'] for r in rs) / sum(r['rounds'] for r in rs))
        return out, seeds
    a_per, seeds = per_seed(a)
    b_per, _ = per_seed(b)
    diffs = np.empty(n)
    for it in range(n):
        idx = rng.integers(0, len(seeds), len(seeds))
        diffs[it] = np.mean([a_per[seeds[i]] for i in idx]) - np.mean([b_per[seeds[i]] for i in idx])
    point = float(np.mean([a_per[s] for s in seeds]) - np.mean([b_per[s] for s in seeds]))
    return {'difference': point, 'p2.5': float(np.percentile(diffs, 2.5)),
            'p97.5': float(np.percentile(diffs, 97.5)),
            'n_seeds': len(seeds), 'n_resample': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=32)
    ap.add_argument('--seed-base', type=int, default=64000000)
    ap.add_argument('--gap', type=int, default=104729)
    ap.add_argument('--out', type=Path, default=_ROOT / 'tenhou_diag' / 'head_to_head')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261021)

    seeds = [args.seed_base + args.gap * i for i in range(args.seeds)]
    agents = {
        'old_192': FullPolicyAgent(checkpoint=_ROOT / 'tenhou_imitation_results' / 'best.pth'),
        'new_2000': FullPolicyAgent(checkpoint=_ROOT / 'tenhou_imitation_v2' / 'best.pth'),
        'init': FullPolicyAgent(checkpoint=_ROOT / 'full_policy_results' / 'local_patterns' / 'initialized.pth'),
        'rule_baseline': BaselineAgent(),
    }
    reports = {}
    for name, agent in agents.items():
        print('evaluating', name, flush=True)
        reports[name] = evaluate(None, seeds, args.out / 'traces' / name, agent)
        r = reports[name]
        print(f'  {name}: matches={r["matches"]} rounds={r["rounds"]} win={r["win_rate"]:.4f} '
              f'deal_in={r["deal_in_rate"]:.4f} rank={r["mean_rank"]:.3f} score={r["mean_score"]:.0f}', flush=True)

    summary = {name: {k: reports[name][k] for k in
                      ('matches', 'rounds', 'wins', 'win_rate', 'deal_in_rate', 'mean_rank', 'mean_score')}
               for name in agents}
    summary['seeds'] = seeds
    # paired old vs new: lower rank/deal_in is better, higher win/score is better
    paired = {}
    for metric in ('rank', 'win_rate', 'deal_in_rate', 'score'):
        paired[f'{metric}_new_minus_old'] = seed_bootstrap_diff(reports['new_2000'], reports['old_192'], metric, rng)
    summary['paired_new_minus_old'] = paired
    (args.out / 'report.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(paired, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
