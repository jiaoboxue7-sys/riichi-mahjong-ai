"""Inspect progress or independently check the six completed P0 reports."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def verify(root):
    manifest = read(root/'manifest.json')
    intervals = read(root/'intervals.json')
    if intervals['source'] != hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest():
        raise ValueError('Intervals do not match manifest')
    total = 0
    seen = set()
    for code, beta in [('A', 2), ('B', 1)]:
        sums = Counter()
        for repeat in range(1, 4):
            name = f'{code}_r{repeat}'
            config = manifest['jobs'][name]
            report = read(root/name/'report.json')
            model = f'E5b{beta}_r{repeat}'
            if (report['config'] != config or config['candidate'] != model
                    or config['parent'] != model+'_prior'):
                raise ValueError(f'Incorrect assignment for {name}')
            expected = {(seed, seat) for seed in config['seeds'] for seat in range(4)}
            if seen.intersection(config['seeds']):
                raise ValueError('Duplicate wall seed')
            seen.update(config['seeds'])
            tables = Counter()
            for row in report['games']:
                expected.remove((row['seed'], row['seat']))
                tables[row['table'], row['seat']] += 1
                for role in ('candidate', 'parent'):
                    player = row['players'][role]
                    if not player['replay_verified'] or not 1 <= player['rank'] <= 4:
                        raise ValueError('Invalid replay or rank')
                    sums[role] += player['rank']
                total += 1
            if expected or len(tables) != 16 or set(tables.values()) != {manifest['total']//96}:
                raise ValueError(f'Incomplete or unbalanced games in {name}')
        rank = intervals['comparisons'][code]['metrics']['rank']
        delta = (sums['candidate'] - sums['parent']) / (manifest['total']//2)
        if abs(delta-rank['delta']) > 1e-12:
            raise ValueError('Rank mismatch')
        print(f"beta={beta} Dynamic={rank['candidate']:.5f} Prior={rank['parent']:.5f} "
              f"delta={delta:+.5f} CI95={rank['ci95']}")
    if total != manifest['total'] or total != read(root/'report.json')['games']:
        raise ValueError('Incorrect total')
    print('Verified games:', total)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    folder = 'p0_check_v1' if args.check else 'p0_e5_dynamic_prior_6144_v1'
    root = Path(__file__).resolve().parent/'diagnostics'/folder
    path = root/'progress.json'
    if path.exists():
        progress = read(path)
        print(progress)
        if progress['state'] == 'completed':
            verify(root)
    else:
        print('No progress saved yet. Check the launch terminal for preflight output.')
