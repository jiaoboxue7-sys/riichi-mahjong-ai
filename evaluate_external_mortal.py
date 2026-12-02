"""One frozen V6 seat against three Mortal agents, with seat rotation and replay."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS
from mortal_bridge import MortalBridge
from play_match import match_result, replay_match
from v6_public_policy import PublicContextAgent

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / 'v6_20261030/frozen_public_5000_20261102/reference_epoch17.pth'
WEIGHTS = ROOT / 'external_models/mortal/mortal.pth'


def summarize(rows):
    games = len(rows)
    rounds = sum(row['rounds'] for row in rows)
    if not games or not rounds:
        raise ValueError('At least one completed game with rounds is required')
    wins = sum(row['wins'] for row in rows)
    deal_ins = sum(row['deal_ins'] for row in rows)
    return {'matches': games,
            'mean_rank': sum(row['rank'] for row in rows) / games,
            'mean_score': sum(row['score'] for row in rows) / games,
            'rounds': rounds, 'wins': wins, 'deal_ins': deal_ins,
            'rank_counts': {str(rank): sum(row['rank'] == rank for row in rows)
                            for rank in range(1, 5)},
            'first_rate': sum(row['rank'] == 1 for row in rows) / games,
            'last_rate': sum(row['rank'] == 4 for row in rows) / games,
            'win_rate_per_round': wins / rounds,
            'deal_in_rate_per_round': deal_ins / rounds}


def print_progress(row, summary, total):
    counts = summary['rank_counts']
    print(f"{summary['matches']}/{total} | seed={row['seed']} seat={row['seat']} "
          f"| rank={row['rank']} score={row['score']:+d}", flush=True)
    print(f"  V6 average rank={summary['mean_rank']:.3f} "
          f"average score={summary['mean_score']:.0f} "
          f"| ranks 1/2/3/4={counts['1']}/{counts['2']}/{counts['3']}/{counts['4']} "
          f"| first={summary['first_rate']:.1%} last={summary['last_rate']:.1%}", flush=True)
    print(f"  rounds={summary['rounds']} wins={summary['wins']} "
          f"win rate={summary['win_rate_per_round']:.1%} "
          f"| deal-ins={summary['deal_ins']} "
          f"deal-in rate={summary['deal_in_rate_per_round']:.1%}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT, help='V6 public checkpoint to evaluate')
    p.add_argument('--seed-base', type=int, default=720000000, help='First evaluation seed')
    args = p.parse_args()
    if args.seeds < 1 or args.seed_base < 0 or args.seed_base + (args.seeds - 1) * 104729 > 2**32 - 1:
        p.error('seeds must be positive and generated seeds must fit uint32')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    v6 = PublicContextAgent(args.checkpoint)
    manifest = {'v6_checkpoint': str(args.checkpoint.resolve()), 'v6_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                'mortal_weights_sha256': hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                'mortal': 'Akagi bundled Mortal v4 format, 32 channels, 2 blocks',
                'setup': 'one frozen V6 versus three independent Mortal agents', 'engine': ENGINE_VERSION,
                'rules': RULE_FLAGS, 'mode': '4p-red-half',
                'seeds': [args.seed_base + i * 104729 for i in range(args.seeds)],
                'seats': [0, 1, 2, 3], 'warning': 'Experimental bridge; small sample; not a strength claim'}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    rows = []
    for seed in manifest['seeds']:
        for seat in range(4):
            game = MatchAdapter(seed)
            mortal = {pid: MortalBridge(pid) for pid in range(4) if pid != seat}
            record = {'format_version': 1, 'engine': f'riichienv=={ENGINE_VERSION}',
                      'mode': '4p-red-half', 'rule_flags': RULE_FLAGS, 'seed': seed,
                      'actions': [], 'completed': False}
            while not game.env.done():
                if game.steps >= 20000:
                    raise RuntimeError('Match exceeded step limit')
                views = game.views()
                choices = {pid: v6.choose(view) if pid == seat else mortal[pid].choose(view, game.env.mjai_log)
                           for pid, view in views.items()}
                record['actions'].append({str(pid): views[pid].candidates[index].key()
                                          for pid, index in choices.items()})
                game.step(choices)
            record['result'] = match_result(game)
            record['completed'] = True
            record['mjai_events'] = game.env.mjai_log
            path = args.output / f'v6_{seed}_{seat}.json'
            path.write_text(json.dumps(record), encoding='utf8')
            if replay_match(path) != record['result']:
                raise RuntimeError('Replay mismatch')
            result = record['result']
            rows.append(dict(seed=seed, seat=seat, rank=result['ranks'][seat],
                             score=result['scores'][seat], rounds=result['rounds'],
                             wins=result['wins'][seat], deal_ins=result['deal_in_rounds'][seat],
                             replay_verified=True))
            (args.output / 'progress.json').write_text(json.dumps(rows, indent=2), encoding='utf8')
            print_progress(rows[-1], summarize(rows), args.seeds * 4)
    summary = summarize(rows)
    (args.output / 'report.json').write_text(json.dumps({'manifest': manifest, 'summary': summary, 'games': rows}, indent=2), encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
