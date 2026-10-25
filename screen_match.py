"""Paired screening match: one seat of the candidate against three of the opponent.

Each cluster is one wall seed played four times, with the candidate in a different
seat each time; the four games share a layout, so clusters (not games) are the
independent unit for the bootstrap. Seeds are derived by hash so that consecutive
indices do not walk a reused generator state, and each layout is fingerprinted to
catch accidental duplicates.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from full_policy import FullPolicyAgent
from play_match import run_match


def derive_seed(day, index):
    digest = hashlib.blake2b(f'v4screen:{day}:{index}'.encode(), digest_size=8).hexdigest()
    return int(digest, 16) % (2**31 - 1)


def layout_fingerprint(events):
    for event in events:
        if event.get('type') == 'start_kyoku':
            payload = json.dumps(event, sort_keys=True, separators=(',', ':'))
            return hashlib.sha256(payload.encode()).hexdigest()[:16]
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--opponent', type=Path, required=True)
    p.add_argument('--clusters', type=int, default=64)
    p.add_argument('--seats', type=int, default=4)
    p.add_argument('--cluster-start', type=int, default=0)
    p.add_argument('--day', default='2026-10-21')
    p.add_argument('--output', type=Path, default=Path('screening_result.json'))
    p.add_argument('--threads', type=int, default=10)
    p.add_argument('--max-steps', type=int, default=20000)
    p.add_argument('--repeats', type=int, default=5000)
    args = p.parse_args()
    if args.clusters < 2 or args.seats < 1:
        p.error('need at least two clusters and one seat')

    torch.set_num_threads(args.threads)
    candidate = FullPolicyAgent(checkpoint=args.candidate)
    opponent = FullPolicyAgent(checkpoint=args.opponent)

    games, fingerprints, seeds = [], [], []
    for index in range(args.cluster_start, args.cluster_start + args.clusters):
        seed = derive_seed(args.day, index)
        seeds.append(seed)
        for seat in range(args.seats):
            agents = {pid: (candidate if pid == seat else opponent) for pid in range(4)}
            record = run_match(seed, agents, output=None, max_steps=args.max_steps)
            result = record['result']
            fingerprint = layout_fingerprint(record['mjai_events'])
            fingerprints.append(fingerprint)
            games.append({'cluster': index - args.cluster_start, 'seed': seed, 'seat': seat,
                          'rank': result['ranks'][seat], 'score': result['scores'][seat],
                          'rounds': result['rounds'], 'wins': result['wins'][seat],
                          'deal_in_rounds': result['deal_in_rounds'][seat],
                          'layout_sha': fingerprint})
            print(f"cluster={index} seat={seat} rank={result['ranks'][seat]} "
                  f"score={result['scores'][seat]:>6} rounds={result['rounds']}", flush=True)

    ranks = np.array([g['rank'] for g in games], dtype=np.float64)
    scores = np.array([g['score'] for g in games], dtype=np.float64)
    rounds = np.array([g['rounds'] for g in games], dtype=np.float64)
    wins = np.array([g['wins'] for g in games], dtype=np.float64)
    deal_ins = np.array([g['deal_in_rounds'] for g in games], dtype=np.float64)
    cluster_ids = np.array([g['cluster'] for g in games])

    def summarise(mask):
        return {'games': int(mask.sum()), 'rounds': int(rounds[mask].sum()),
                'mean_rank': float(ranks[mask].mean()),
                'mean_score': float(scores[mask].mean()),
                'win_rate': float(wins[mask].sum()/max(1., rounds[mask].sum())),
                'deal_in_rate': float(deal_ins[mask].sum()/max(1., rounds[mask].sum())),
                'first_rate': float((ranks[mask] == 1).mean()),
                'last_rate': float((ranks[mask] == 4).mean())}

    rng = np.random.default_rng(20261021)
    clusters = sorted(set(cluster_ids))
    by_cluster = [np.where(cluster_ids == c)[0] for c in clusters]
    boot = np.empty(args.repeats)
    for start in range(0, args.repeats, 250):
        stop = min(args.repeats, start + 250)
        picks = rng.integers(0, len(clusters), size=(stop - start, len(clusters)))
        for row, pick in enumerate(picks):
            idx = np.concatenate([by_cluster[p] for p in pick])
            boot[start + row] = ranks[idx].mean()

    # Seats inside one cluster deliberately share a wall seed, so a repeated
    # fingerprint only signals reuse when it spans two different clusters.
    layouts = {}
    for game in games:
        if game['layout_sha']:
            layouts.setdefault(game['layout_sha'], set()).add(game['cluster'])
    duplicate_layouts = sorted(item for item, clusters_ in layouts.items() if len(clusters_) > 1)
    result = {'candidate': str(args.candidate), 'opponent': str(args.opponent),
              'clusters': args.clusters, 'seats': args.seats, 'games': len(games),
              'seed_rule': f'blake2b("v4screen:{args.day}:<index>")', 'seeds_unique': len(set(seeds)) == len(seeds),
              'duplicate_layout_fingerprints': duplicate_layouts,
              'summary': summarise(np.ones(len(games), dtype=bool)),
              'mean_rank_ci95': np.quantile(boot, [0.025, 0.975]).tolist(),
              'bootstrap_repeats': args.repeats,
              'by_seat': {seat: summarise(np.array([g['seat'] == seat for g in games]))
                          for seat in range(args.seats)},
              'games_detail': games}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    summary = result['summary']
    print(f"mean_rank={summary['mean_rank']:.3f} "
          f"95%CI=[{result['mean_rank_ci95'][0]:.3f}, {result['mean_rank_ci95'][1]:.3f}] "
          f"win_rate={summary['win_rate']:.3f} deal_in={summary['deal_in_rate']:.3f} "
          f"games={summary['games']}")
    if duplicate_layouts:
        print(f'WARNING: {len(duplicate_layouts)} duplicated layouts across seeds')


if __name__ == '__main__':
    main()
