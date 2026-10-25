"""Make compact per-match shards after strict, whole-match replay validation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from env_adapter import ENGINE_VERSION, RULE_FLAGS
from full_policy import KINDS
from tenhou_replay import replay_game


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def temporal_splits(games):
    days = sorted({x['id'][:8] for x in games})
    if len(days) < 3:
        raise ValueError('Need at least three dates for temporal train/validation/test separation')
    return {day: ('test' if day == days[-1] else 'validation' if day == days[-2] else 'train')
            for day in days}


def save_shard(path, samples, labels, kinds):
    offsets = np.cumsum([0]+[len(x.actions) for x in samples], dtype=np.int64)
    np.savez_compressed(path,
                        tiles=np.stack([x.tiles for x in samples]).astype(np.float16),
                        global_state=np.stack([x.global_state for x in samples]).astype(np.float16),
                        actions=np.concatenate([x.actions for x in samples]).astype(np.float16),
                        offsets=offsets, labels=np.asarray(labels, dtype=np.int16),
                        kinds=np.asarray([KINDS.index(k) for k in kinds], dtype=np.uint8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('tenhou_data'))
    args = p.parse_args()
    root = args.directory
    source = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    date_split = temporal_splits(source['games'])
    (root/'shards').mkdir(exist_ok=True)
    report = {'schema': 'tenhou-observable-decisions-v1', 'engine': ENGINE_VERSION,
              'rule_flags': RULE_FLAGS, 'source_manifest_sha256': checksum(root/'manifest.json'),
              'code_sha256': {name: checksum(name) for name in ('tenhou_replay.py', 'full_policy.py')},
              'split_policy': 'Whole matches; latest date test, preceding date validation, earlier dates train',
              'date_split': date_split, 'games': [], 'rejected': []}
    totals = {key: Counter() for key in ('train', 'validation', 'test')}
    for i, record in enumerate(source['games']):
        path = root/'raw'/(record['id']+'.xml')
        try:
            if checksum(path) != record['sha256']:
                raise ValueError('Raw file checksum differs from provenance manifest')
            samples, labels, kinds, rounds = replay_game(path)
            shard = root/'shards'/(record['id']+'.npz')
            save_shard(shard, samples, labels, kinds)
            split = date_split[record['id'][:8]]
            counts = Counter(kinds)
            totals[split].update(counts)
            report['games'].append({'id': record['id'], 'split': split,
                                    'raw_sha256': record['sha256'], 'shard_sha256': checksum(shard),
                                    'samples': len(samples), 'rounds': len(rounds),
                                    'label_counts': dict(counts), 'round_audit': rounds})
        except Exception as exc:
            report['rejected'].append({'id': record['id'], 'error': str(exc)})
            print(f'rejected {record["id"]}: {exc}', flush=True)
        if (i+1) % 8 == 0 or i+1 == len(source['games']):
            print(f'parsed {i+1}/{len(source["games"])}; accepted={len(report["games"])}; '
                  f'rejected={len(report["rejected"])}', flush=True)
        report['summary'] = {split: {'games': sum(r['split'] == split for r in report['games']),
                                      'samples': sum(counts.values()), 'labels': dict(counts)}
                             for split, counts in totals.items()}
        (root/'dataset_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if min(r['games'] for r in report['summary'].values()) < 8:
        raise RuntimeError('Too few accepted whole matches in at least one split')
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
