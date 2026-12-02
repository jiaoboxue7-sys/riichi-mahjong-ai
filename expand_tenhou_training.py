"""Extend the frozen v2 train split without re-splitting any existing games.

Only official, locally indexed Tenhou logs are downloaded. No model is loaded,
no optimizer is constructed, and no simulated matches are generated. Run `plan`,
then `build`, then `verify`. Downloads are rate limited and resumable.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import threading
import time
import urllib.request

from fetch_tenhou_gold import INDEX_ENTRY_RE, entry_date, index_kind_ok, parse_date, qualify

ROOT = Path(__file__).resolve().parent
SCHEMA = 'tenhou-training-expansion-v1'
SOURCE_FILES = ('expand_tenhou_training.py', 'fetch_tenhou_gold.py',
                'build_tenhou_dataset.py', 'tenhou_replay.py', 'env_adapter.py',
                'full_policy.py', 'transformer.py', 'tenhou_pipeline.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def date_quotas(dates, count):
    dates = sorted(set(dates))
    require(bool(dates) and count >= len(dates), 'Need at least one game per selected date')
    base, remainder = divmod(count, len(dates))
    return {date: base + (i < remainder) for i, date in enumerate(dates)}


def evenly_spaced(values, count):
    require(1 <= count <= len(values), 'Insufficient distinct candidate dates')
    if count == 1:
        return [values[len(values) // 2]]
    return [values[round(i * (len(values) - 1) / (count - 1))] for i in range(count)]


def plan(args):
    base, output = args.base.resolve(), args.directory.resolve()
    require(not output.exists(), 'Output exists; use its existing plan to resume')
    manifests = [base] + [p.resolve() for p in args.exclude]
    require(len(set(manifests)) == len(manifests), 'Duplicate source/exclusion directory')
    corpus = read_json(base / 'dataset_manifest.json')
    require(corpus['schema'] == 'tenhou-observable-decisions-v1', 'Unsupported base schema')
    train = [g for g in corpus['games'] if g['split'] == 'train']
    additions = args.target_train - len(train)
    require(additions > 0, 'Target must exceed the existing train count')
    protected_dates, banned_ids, banned_hashes = set(), set(), set()
    inputs = {}
    for folder in manifests:
        path = folder / 'dataset_manifest.json'
        m = read_json(path)
        inputs[str(path)] = digest(path)
        # New dates are disjoint from ALL prior dates, including prior train.
        protected_dates.update(m['date_split'])
        for game in m['games']:
            require(parse_date(game['id']) in m['date_split'], 'Manifest date mismatch')
            banned_ids.add(game['id'])
            banned_hashes.add(game['raw_sha256'])
    source_manifest = base / 'manifest.json'
    inputs[str(source_manifest)] = digest(source_manifest)
    cutoff = min(d for d, split in corpus['date_split'].items() if split != 'train')
    cached_index = args.index_cache.resolve() / 'official_index_old.txt'
    entries = INDEX_ENTRY_RE.findall(cached_index.read_text(encoding='utf-8'))
    grouped = {}
    for name, size in entries:
        date = entry_date(name)
        if date and date < cutoff and date not in protected_dates:
            grouped.setdefault(date, []).append((name, int(size)))
    dates = evenly_spaced(sorted(grouped), args.new_dates)
    candidates, indices = [], {}
    seen = set()
    for date in dates:
        rows = []
        for name, size in grouped[date]:
            path = args.index_cache.resolve() / 'indices' / Path(name).name
            require(path.is_file() and path.stat().st_size == size,
                    f'Missing or changed cached official index: {path}')
            indices[str(path)] = digest(path)
            text = gzip.decompress(path.read_bytes()).decode('utf-8')
            for game_id in re.findall(r'log=([0-9a-z-]+)', text):
                if (parse_date(game_id) != date or not index_kind_ok(game_id)
                        or game_id in banned_ids or game_id in seen):
                    continue
                seen.add(game_id)
                rows.append({'id': game_id, 'date': date, 'index': name})
        rows.sort(key=lambda r: hashlib.sha256(r['id'].encode()).digest())
        candidates.extend(rows)
    quotas = date_quotas(dates, additions)
    available = Counter(r['date'] for r in candidates)
    require(all(available[d] >= quotas[d] for d in dates), 'Insufficient candidate quota')
    output.mkdir(parents=True, exist_ok=False)
    for sub in ('raw', 'shards', 'accepted', 'indices'):
        (output / sub).mkdir()
    shutil.copy2(cached_index, output / 'official_index_old.txt')
    for path in indices:
        shutil.copy2(path, output / 'indices' / Path(path).name)
    protocol = {
        'schema': SCHEMA, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'base': str(base), 'directory': str(output),
        'target_train': args.target_train, 'base_train': len(train),
        'new_train': additions, 'new_date_quotas': quotas, 'before_date': cutoff,
        'existing_manifests': inputs,
        'code_sha256': {name: digest(ROOT / name) for name in SOURCE_FILES},
        'official_index_sha256': digest(cached_index), 'cached_indices_sha256': indices,
        'banned_dates': sorted(protected_dates), 'banned_ids': sorted(banned_ids),
        'banned_raw_sha256': sorted(banned_hashes), 'candidates': candidates,
        'selection': 'Evenly spaced new dates before base validation; SHA-sorted IDs; '
                     'fixed date quotas; 4p red/kuitan hanchan; all players >=7 dan; '
                     'strict full logged-match replay; no outcome/performance filter',
        'delay_seconds': args.delay, 'workers': args.workers,
        'unchanged_holdouts': ['base validation', 'base test', 'external gold'],
    }
    write_json(output / 'expansion_plan.json', protocol)
    (output / 'expansion_plan.sha256').write_text(digest(output / 'expansion_plan.json'),
                                                 encoding='ascii')
    print(json.dumps({'new_train': additions, 'new_dates': len(dates),
                      'candidates': len(candidates), 'quotas': quotas}, indent=2), flush=True)


def load_plan(directory):
    directory = Path(directory).resolve()
    path = directory / 'expansion_plan.json'
    require(digest(path) == (directory / 'expansion_plan.sha256').read_text().strip(),
            'Expansion plan checksum changed')
    p = read_json(path)
    require(p['schema'] == SCHEMA and Path(p['directory']) == directory, 'Plan identity mismatch')
    for name, expected in p['code_sha256'].items():
        require(digest(ROOT / name) == expected, f'Source code changed: {name}')
    for name, expected in p['existing_manifests'].items():
        require(digest(name) == expected, f'Existing manifest changed: {name}')
    return p


def checked_copy(source, target, expected):
    require(digest(source) == expected, f'Source checksum mismatch: {source}')
    if not target.exists():
        temp = target.with_suffix(target.suffix + '.tmp')
        shutil.copy2(source, temp)
        require(digest(temp) == expected, f'Copy checksum mismatch: {target}')
        temp.replace(target)
    require(digest(target) == expected, f'Existing output file changed: {target}')


def validate_new_records(records, p):
    seen_ids, seen_hashes = set(p['banned_ids']), set(p['banned_raw_sha256'])
    counts = Counter()
    for r in records:
        game_id, raw_hash = r['id'], r['raw_sha256']
        date = parse_date(game_id)
        require(date in p['new_date_quotas'] and date not in p['banned_dates'],
                'New game date violates isolation')
        require(game_id not in seen_ids and raw_hash not in seen_hashes, 'Duplicate game/content')
        require(r['split'] == 'train' and r['samples'] > 0, 'Invalid new train record')
        require(sum(r['label_counts'].values()) == r['samples'], 'Sample count mismatch')
        counts[date] += 1
        require(counts[date] <= p['new_date_quotas'][date], 'Date quota exceeded')
        seen_ids.add(game_id)
        seen_hashes.add(raw_hash)
    return counts


def signature(tiles, state, actions, label, kind):
    import numpy as np
    h = hashlib.sha256(np.asarray([len(actions), label, kind], dtype='<i8').tobytes())
    for array in (tiles, state, actions):
        h.update(np.asarray(array, dtype='<f2', order='C').tobytes())
    return h.digest()


def check_encoder_compatibility(base, corpus):
    """Replay one existing train game; compare the multiset of exact decisions."""
    import numpy as np
    from full_policy import KINDS
    from tenhou_replay import replay_game
    record = next(r for r in corpus['games'] if r['split'] == 'train')
    samples, labels, kinds, _ = replay_game(base / 'raw' / (record['id'] + '.xml'))
    actual = Counter(signature(s.tiles, s.global_state, s.actions, y, KINDS.index(k))
                     for s, y, k in zip(samples, labels, kinds))
    with np.load(base / 'shards' / (record['id'] + '.npz'), allow_pickle=False) as a:
        expected = Counter(signature(a['tiles'][i], a['global_state'][i],
                                     a['actions'][a['offsets'][i]:a['offsets'][i+1]],
                                     a['labels'][i], a['kinds'][i])
                           for i in range(record['samples']))
    require(actual == expected, 'Current replay encoder differs from old shard content')
    return {'game_id': record['id'], 'samples': len(samples), 'exact_multiset_match': True}


class LogFetcher:
    def __init__(self, delay):
        self.delay, self.next_request = delay, 0.0
        self.lock = threading.Lock()

    def __call__(self, row):
        last = None
        for _ in range(3):
            with self.lock:
                pause = max(0.0, self.next_request - time.monotonic())
                if pause:
                    time.sleep(pause)
                self.next_request = time.monotonic() + self.delay
            try:
                request = urllib.request.Request('https://tenhou.net/0/log/?' + row['id'],
                                                 headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(request, timeout=30) as response:
                    return response.read(), None
            except Exception as exc:
                last = f'{type(exc).__name__}: {exc}'
        return None, last


def build(args):
    p = load_plan(args.directory)
    root, base = Path(p['directory']), Path(p['base'])
    lock = root / 'expansion.lock'
    with lock.open('x', encoding='ascii') as stream:
        import os
        stream.write(str(os.getpid()))
    try:
        _build(root, base, p)
    finally:
        lock.unlink()


def _build(root, base, p):
    from build_tenhou_dataset import save_shard
    from env_adapter import ENGINE_VERSION, RULE_FLAGS
    from tenhou_replay import replay_game
    corpus = read_json(base / 'dataset_manifest.json')
    require(corpus['engine'] == ENGINE_VERSION and corpus['rule_flags'] == RULE_FLAGS,
            'Engine/rules differ from base corpus')
    compatibility = check_encoder_compatibility(base, corpus)
    print('Old encoder/shard equivalence verified:', compatibility, flush=True)
    for record in corpus['games']:
        for sub, ext, key in (('raw', '.xml', 'raw_sha256'), ('shards', '.npz', 'shard_sha256')):
            checked_copy(base / sub / (record['id'] + ext),
                         root / sub / (record['id'] + ext), record[key])
    records = [read_json(path) for path in sorted((root / 'accepted').glob('*.json'))]
    counts = validate_new_records(records, p)
    for r in records:
        require(digest(root / 'raw' / (r['id'] + '.xml')) == r['raw_sha256'], 'Resume raw mismatch')
        require(digest(root / 'shards' / (r['id'] + '.npz')) == r['shard_sha256'], 'Resume shard mismatch')
    seen_ids = {r['id'] for r in records}
    hashes = set(p['banned_raw_sha256']) | {r['raw_sha256'] for r in records}
    rejected_file = root / 'rejected.jsonl'
    rejected = [json.loads(line) for line in rejected_file.read_text('utf-8').splitlines()] if rejected_file.exists() else []
    # Transport failures are retryable on resume; source/replay failures are retained.
    skip = seen_ids | {r['id'] for r in rejected if r['stage'] != 'transport'}
    queues = {}
    for row in p['candidates']:
        if row['id'] not in skip:
            queues.setdefault(row['date'], deque()).append(row)
    pending, inflight = deque(), Counter()
    fetcher = LogFetcher(p['delay_seconds'])
    consecutive_transport_failures = 0
    started = time.monotonic()
    print(f'Resuming: {len(records)}/{p["new_train"]} new games; requests >= '
          f'{p["delay_seconds"]} seconds apart', flush=True)

    def next_row():
        available = [d for d, q in queues.items() if q and not inflight[d]
                     and counts[d] < p['new_date_quotas'][d]]
        if not available:
            return None
        date = min(available, key=lambda d: (counts[d], d))
        return queues[date].popleft()

    def reject(row, stage, exc):
        item = {'id': row['id'], 'date': row['date'], 'stage': stage, 'error': str(exc)}
        with rejected_file.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
        rejected.append(item)
        print(f'Rejected {row["id"]} [{stage}]: {exc}', flush=True)

    with ThreadPoolExecutor(max_workers=p['workers']) as pool:
        while len(records) < p['new_train']:
            while len(pending) < p['workers']:
                row = next_row()
                if row is None:
                    break
                raw = root / 'raw' / (row['id'] + '.xml')
                future = pool.submit(lambda path=raw: (path.read_bytes(), None)) if raw.exists() else pool.submit(fetcher, row)
                pending.append((row, future))
                inflight[row['date']] += 1
            require(bool(pending), 'Insufficient accepted games for fixed date quotas; see rejection log')
            row, future = pending.popleft()
            data, error = future.result()
            inflight[row['date']] -= 1
            if error:
                reject(row, 'transport', error)
                consecutive_transport_failures += 1
                require(consecutive_transport_failures < 5,
                        'Five consecutive transport failures; stopped without weakening criteria')
                continue
            consecutive_transport_failures = 0
            try:
                require(qualify(data), 'Not complete four-player red/kuitan hanchan with all >=7 dan')
                raw_hash = hashlib.sha256(data).hexdigest()
                require(raw_hash not in hashes, 'Duplicate raw content')
                raw = root / 'raw' / (row['id'] + '.xml')
                if not raw.exists():
                    raw.write_bytes(data)
                samples, labels, kinds, rounds = replay_game(raw)
                require(bool(samples) and len(samples) == len(labels) == len(kinds), 'Empty/inconsistent replay')
            except Exception as exc:
                reject(row, 'qualification_or_replay', exc)
                continue
            shard = root / 'shards' / (row['id'] + '.npz')
            # Write/storage errors are fatal, never silently treated as bad source games.
            save_shard(shard, samples, labels, kinds)
            record = {'id': row['id'], 'split': 'train', 'raw_sha256': raw_hash,
                      'shard_sha256': digest(shard), 'samples': len(samples),
                      'rounds': len(rounds), 'label_counts': dict(Counter(kinds)),
                      'round_audit': rounds, 'source': 'https://tenhou.net/0/log/?' + row['id'],
                      'index': row['index'], 'date': row['date']}
            write_json(root / 'accepted' / (row['id'] + '.json'), record)
            records.append(record)
            counts[row['date']] += 1
            hashes.add(raw_hash)
            progress = {'accepted_new': len(records), 'target_new': p['new_train'],
                        'total_train': p['base_train'] + len(records),
                        'rejections': len(rejected), 'accepted_per_date': dict(counts),
                        'elapsed_this_run_seconds': round(time.monotonic() - started, 1)}
            write_json(root / 'progress.json', progress)
            if len(records) % 20 == 0 or len(records) == p['new_train']:
                print(f'Accepted new {len(records)}/{p["new_train"]}; '
                      f'total train {progress["total_train"]}; rejected {len(rejected)}; '
                      f'elapsed {progress["elapsed_this_run_seconds"]}s', flush=True)
    validate_new_records(records, p)
    require(dict(counts) == p['new_date_quotas'], 'Final per-date quota mismatch')
    all_games = corpus['games'] + sorted(records, key=lambda r: r['id'])
    source = read_json(base / 'manifest.json')
    source['games'] = source['games'] + [dict(id=r['id'], sha256=r['raw_sha256'],
                                            bytes=(root / 'raw' / (r['id'] + '.xml')).stat().st_size,
                                            source=r['source'], index=r['index']) for r in records]
    source['selection'] = p['selection']
    source['expansion_plan_sha256'] = digest(root / 'expansion_plan.json')
    source['rejected_expansion'] = rejected
    write_json(root / 'manifest.json', source)
    report = dict(corpus, games=all_games, rejected=corpus.get('rejected', []) + rejected,
                  split_policy='Preserve every base split; append only train on pre-validation new dates',
                  source_manifest_sha256=digest(root / 'manifest.json'),
                  date_split=dict(corpus['date_split'], **{d: 'train' for d in counts}),
                  code_sha256=p['code_sha256'], expansion_schema=SCHEMA,
                  expansion_plan_sha256=digest(root / 'expansion_plan.json'),
                  base_manifest_sha256=digest(base / 'dataset_manifest.json'),
                  compatibility_check=compatibility)
    report['summary'] = summarize(all_games)
    write_json(root / 'dataset_manifest.json', report)
    verify(argparse.Namespace(directory=root))


def summarize(games):
    result = {}
    for split in ('train', 'validation', 'test'):
        rows = [r for r in games if r['split'] == split]
        counts = Counter()
        for r in rows:
            counts.update(r['label_counts'])
        result[split] = {'games': len(rows), 'samples': sum(r['samples'] for r in rows),
                         'labels': dict(counts)}
    return result


def verify(args):
    import numpy as np
    from tenhou_pipeline import validate_shard
    root = args.directory.resolve()
    p = load_plan(root)
    corpus, base = read_json(root / 'dataset_manifest.json'), read_json(Path(p['base']) / 'dataset_manifest.json')
    old = {r['id']: r for r in base['games']}
    additions = [r for r in corpus['games'] if r['id'] not in old]
    counts = validate_new_records(additions, p)
    require(dict(counts) == p['new_date_quotas'], 'Missing new date quotas')
    require(len(corpus['games']) == len(old) + p['new_train'], 'Wrong total game count')
    seen_ids, seen_hashes = set(), set()
    for i, r in enumerate(corpus['games']):
        game_id = r['id']
        require(game_id not in seen_ids and r['raw_sha256'] not in seen_hashes, 'Duplicate ID/content')
        seen_ids.add(game_id)
        seen_hashes.add(r['raw_sha256'])
        if game_id in old:
            require(r == old[game_id], 'Base game metadata/split changed')
        require(corpus['date_split'][parse_date(game_id)] == r['split'], 'Date/split mismatch')
        for sub, ext, key in (('raw', '.xml', 'raw_sha256'), ('shards', '.npz', 'shard_sha256')):
            require(digest(root / sub / (game_id + ext)) == r[key], f'Output file checksum mismatch: {game_id}')
        with np.load(root / 'shards' / (game_id + '.npz'), allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        validate_shard(data)
        from full_policy import KINDS
        require(len(data['labels']) == r['samples'], 'Actual shard sample count differs')
        require(dict(Counter(KINDS[int(k)] for k in data['kinds'])) == r['label_counts'],
                'Actual shard label counts differ')
        if (i + 1) % 500 == 0:
            print(f'Verified {i+1}/{len(corpus["games"])} raw/shard pairs', flush=True)
    summary = summarize(corpus['games'])
    require(summary == corpus['summary'] and summary['train']['games'] == p['target_train'], 'Summary mismatch')
    for split in ('validation', 'test'):
        require(summary[split] == base['summary'][split], 'Base holdout counts changed')
    require(corpus['source_manifest_sha256'] == digest(root / 'manifest.json'), 'Source manifest mismatch')
    load_plan(root)  # Recheck all frozen sources after the complete audit.
    audit = {'completed': True, 'passed': True, 'summary': summary,
             'new_train_games': len(additions), 'new_train_dates': len(counts),
             'new_ids_intersect_prior': 0, 'new_raw_hashes_intersect_prior': 0,
             'new_dates_intersect_prior': 0, 'base_games_metadata_unchanged': True,
             'base_raw_and_shard_copies_verified': True, 'all_output_shards_structurally_verified': True,
             'external_holdouts_metadata_only': True, 'training_or_model_inference_run': False,
             'dataset_manifest_sha256': digest(root / 'dataset_manifest.json')}
    write_json(root / 'expansion_audit.json', audit)
    (root / 'EXPANSION.md').write_text(
        '# 5,000-game training corpus\n\n' +
        '\n'.join(f'- {s}: {v["games"]:,} games; {v["samples"]:,} decisions.' for s, v in summary.items()) +
        f'\n\nAdded {len(additions):,} train games across {len(counts)} new dates. '
        'Every original split and shard is preserved. External holdout files were not read. '
        'No training or model inference was run.\n\n'
        'Existing context-sampling indices and frozen v6 configs belong to the old corpus; '
        'prepare a separate protocol before training on this dataset.\n', encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('plan')
    prepare.add_argument('--directory', type=Path, default=ROOT / 'tenhou_data_5000')
    prepare.add_argument('--base', type=Path, default=ROOT / 'tenhou_data_v2')
    prepare.add_argument('--exclude', type=Path, nargs='+', default=[ROOT / 'tenhou_data', ROOT / 'tenhou_data_gold'])
    prepare.add_argument('--index-cache', type=Path, default=ROOT / 'tenhou_data_gold')
    prepare.add_argument('--target-train', type=int, default=5000)
    prepare.add_argument('--new-dates', type=int, default=60)
    prepare.add_argument('--delay', type=float, default=1.0)
    prepare.add_argument('--workers', type=int, default=4)
    for name in ('build', 'verify'):
        sub = commands.add_parser(name)
        sub.add_argument('--directory', type=Path, default=ROOT / 'tenhou_data_5000')
    args = parser.parse_args()
    if args.command == 'plan':
        require(args.delay >= 1.0 and 1 <= args.workers <= 4, 'Delay >=1 second; workers 1..4')
    {'plan': plan, 'build': build, 'verify': verify}[args.command](args)


if __name__ == '__main__':
    main()
