"""Paired V6 versus V5 half-game benchmark against frozen V4-B opponents."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from env_adapter import ENGINE_VERSION, RULE_FLAGS
from full_policy import FullPolicyAgent
from play_match import replay_match, run_match
from v6_public_policy import PublicContextAgent

ROOT = Path(__file__).resolve().parent
V6 = ROOT / 'v6_20261030/frozen_public_5000_20261102/reference_epoch17.pth'
V5 = ROOT / 'tenhou_imitation_v5/best.pth'
OPPONENT = ROOT / 'tenhou_imitation_v4_B/best.pth'
AGENTS = {}


def initialize():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    AGENTS['v6'] = PublicContextAgent(V6)
    AGENTS['v5'] = FullPolicyAgent(checkpoint=V5)
    AGENTS['opponent'] = FullPolicyAgent(checkpoint=OPPONENT)


def play(job):
    arm, seed, seat, output = job
    agents = {p: AGENTS[arm] if p == seat else AGENTS['opponent'] for p in range(4)}
    path = Path(output) / f'{arm}_{seed}_{seat}.json'
    record = run_match(seed, agents, path)
    result = record['result']
    if replay_match(path) != result:
        raise RuntimeError('Replay mismatch')
    return dict(arm=arm, seed=seed, seat=seat, rank=result['ranks'][seat],
                score=result['scores'][seat], rounds=result['rounds'],
                wins=result['wins'][seat], deal_ins=result['deal_in_rounds'][seat],
                trace=path.name, replay_verified=True)


def summarize(rows, seeds):
    expected = {(arm, seed, seat) for arm in ('v5', 'v6') for seed in seeds for seat in range(4)}
    if {(r['arm'], r['seed'], r['seat']) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError('Incomplete or duplicate paired matches')
    rng = np.random.default_rng(20261128)
    picks = rng.integers(0, len(seeds), (10000, len(seeds)))
    result, blocks = {}, {}
    for arm in ('v5', 'v6'):
        items = [r for r in rows if r['arm'] == arm]
        ranks = np.array([r['rank'] for r in items])
        rounds = sum(r['rounds'] for r in items)
        blocks[arm] = np.array([[np.mean([r['rank'] for r in items if r['seed'] == s]),
                                 np.mean([r['score'] for r in items if r['seed'] == s])]
                                for s in seeds])
        result[arm] = dict(matches=len(items), rounds=rounds, mean_rank=float(ranks.mean()),
            mean_score=float(np.mean([r['score'] for r in items])),
            first_rate=float(np.mean(ranks == 1)), last_rate=float(np.mean(ranks == 4)),
            win_rate_per_round=sum(r['wins'] for r in items) / rounds,
            deal_in_rate_per_round=sum(r['deal_ins'] for r in items) / rounds)
    diff = blocks['v6'] - blocks['v5']
    ci = np.quantile(diff[picks].mean(axis=1), [.025, .975], axis=0)
    result['v6_minus_v5'] = dict(mean_rank=float(diff[:, 0].mean()),
        mean_rank_ci95=ci[:, 0].tolist(), mean_score=float(diff[:, 1].mean()),
        mean_score_ci95=ci[:, 1].tolist())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    if a.seeds < 2 or a.workers < 1:
        p.error('Need at least two seeds and one worker')
    a.output.mkdir(parents=True, exist_ok=False)
    seeds = [610000000 + 104729 * i for i in range(a.seeds)]
    checkpoints = {name: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                   for name, path in [('v6', V6), ('v5', V5), ('opponent', OPPONENT)]}
    manifest = dict(seeds=seeds, seats=list(range(4)), arms=['v5', 'v6'],
                    opponents='three frozen V4-B FullPolicyAgent instances', checkpoints=checkpoints,
                    engine=ENGINE_VERSION, rules=RULE_FLAGS, mode='4p-red-half',
                    seed_cluster_bootstrap=10000, python=sys.version, torch=str(torch.__version__),
                    caveat='Same seed pairs initial conditions; trajectories diverge. Four seat rotations are correlated. Fixed opponent only.')
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    jobs = [(arm, seed, seat, str(a.output.resolve())) for seed in seeds for seat in range(4) for arm in ('v5', 'v6')]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=initialize) as pool:
        for row in pool.map(play, jobs):
            rows.append(row)
            (a.output / 'progress.json').write_text(json.dumps({'completed': len(rows), 'total': len(jobs), 'rows': rows}, indent=2), encoding='utf8')
            print(f"{len(rows)}/{len(jobs)} {row['arm']} seed={row['seed']} seat={row['seat']} rank={row['rank']}", flush=True)
    report = {'manifest': manifest, 'summary': summarize(rows, seeds), 'games': rows}
    (a.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
