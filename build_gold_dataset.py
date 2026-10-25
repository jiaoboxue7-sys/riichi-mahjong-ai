"""Build a test-only gold holdout with strict replay and a zero-intersection audit.

The gold dataset produces NO train or validation samples: every accepted match
is split 'test'. It reuses the exact replay/encode/candidate machinery of the
training pipeline, so samples are comparable. This script never loads a model
and never produces predictions.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from env_adapter import ENGINE_VERSION, RULE_FLAGS
from full_policy import KINDS
from tenhou_replay import replay_game
from build_tenhou_dataset import checksum, save_shard
from fetch_tenhou_gold import load_existing_bans, parse_date


def audit_intersection(games, existing):
    """Return date/id/raw-hash overlaps with existing datasets (must all be empty)."""
    intersection = {'dates': [], 'ids': [], 'raw_sha256': []}
    for game in games:
        date = parse_date(game['id'])
        if date in existing['dates']:
            intersection['dates'].append({'id': game['id'], 'date': date})
        if game['id'] in existing['ids']:
            intersection['ids'].append(game['id'])
        if game['sha256'] in existing['raw_sha256']:
            intersection['raw_sha256'].append(game['id'])
    return intersection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('tenhou_data_gold'))
    p.add_argument('--existing', type=Path, action='append', default=None,
                   help='dataset directories the gold set must be disjoint from')
    p.add_argument('--min-games', type=int, default=100)
    p.add_argument('--min-dates', type=int, default=5)
    args = p.parse_args()
    if args.min_games < 3 or args.min_dates < 1:
        p.error('min-games>=3 and min-dates>=1')

    root = args.directory
    source = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    existing = load_existing_bans(args.existing or [Path('tenhou_data_v2')])
    if len({g['id'] for g in source['games']}) != len(source['games']):
        raise SystemExit('Duplicate game id in gold download manifest')

    # Pre-build intersection audit: must be zero before any shard is written.
    intersection = audit_intersection(source['games'], existing)
    if any(intersection.values()):
        raise SystemExit('Gold intersects existing datasets; aborting: '
                         + json.dumps(intersection, indent=2))

    (root/'shards').mkdir(exist_ok=True)
    report = {'schema': 'tenhou-observable-decisions-v1', 'engine': ENGINE_VERSION,
              'rule_flags': RULE_FLAGS,
              'source_manifest_sha256': checksum(root/'manifest.json'),
              'code_sha256': {name: checksum(name) for name in ('tenhou_replay.py', 'full_policy.py')},
              'split_policy': 'gold: every accepted whole match is test-only; no train or validation',
              'existing_manifests': [str(x) for x in args.existing],
              'date_split': {}, 'games': [], 'rejected': [], 'summary': None,
              'gold_audit': None}
    totals = Counter()
    per_day = Counter()
    for i, record in enumerate(source['games']):
        path = root/'raw'/(record['id']+'.xml')
        try:
            if checksum(path) != record['sha256']:
                raise ValueError('Raw file checksum differs from download manifest')
            samples, labels, kinds, rounds = replay_game(path)
            shard = root/'shards'/(record['id']+'.npz')
            save_shard(shard, samples, labels, kinds)
            date = parse_date(record['id'])
            counts = Counter(kinds)
            totals.update(counts)
            per_day[date] += 1
            report['date_split'][date] = 'test'
            report['games'].append({'id': record['id'], 'split': 'test', 'date': date,
                                    'raw_sha256': record['sha256'], 'shard_sha256': checksum(shard),
                                    'samples': len(samples), 'rounds': len(rounds),
                                    'label_counts': dict(counts), 'round_audit': rounds,
                                    'source': record.get('source')})
        except Exception as exc:
            report['rejected'].append({'id': record['id'], 'error': str(exc)})
            print(f'rejected {record["id"]}: {exc}', flush=True)
        if (i+1) % 8 == 0 or i+1 == len(source['games']):
            report['summary'] = {'train': {'games': 0, 'samples': 0, 'labels': {}},
                                 'validation': {'games': 0, 'samples': 0, 'labels': {}},
                                 'test': {'games': len(report['games']),
                                          'samples': sum(totals.values()), 'labels': dict(totals)}}
            report['gold_audit'] = {'intersection': intersection,
                                    'intersection_is_zero': not any(intersection.values()),
                                    'per_day': dict(sorted(per_day.items())),
                                    'min_games': args.min_games, 'min_dates': args.min_dates,
                                    'accepted_games': len(report['games']),
                                    'accepted_dates': len(per_day),
                                    'rejected': len(report['rejected']),
                                    'kind_support': dict(totals)}
            (root/'dataset_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            (root/'gold_audit.json').write_text(json.dumps(report['gold_audit'], indent=2), encoding='utf-8')

    if len(report['games']) < args.min_games or len(per_day) < args.min_dates:
        print(json.dumps(report['gold_audit'], indent=2, ensure_ascii=False), flush=True)
        raise SystemExit(2)  # explicit non-zero: do not loosen isolation or size targets
    print(json.dumps(report['gold_audit'], indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
