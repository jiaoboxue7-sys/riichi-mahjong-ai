"""Training-only context sidecars and matched index plans. Never trains a model.

build replays recorded TRAIN games, not newly generated policy games. plan only
draws integer indices and suit permutations; it does not load policy checkpoints.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SCHEMA = 'train-public-contexts-v2'
TAGS = ('call_pass', 'open_unriichi_threat', 'south3_or_later')
KINDS = ('discard', 'chi', 'pon', 'daiminkan', 'ron', 'riichi', 'tsumo',
         'pass', 'ankan', 'kakan', 'kyushu_kyuhai', 'kita')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def new_output(path):
    path = Path(path).resolve()
    require(not path.exists(), f'Output exists; preserve it and choose a new directory: {path}')
    path.mkdir(parents=True, exist_ok=False)
    return path


def training_records(data):
    manifest = read_json(Path(data) / 'dataset_manifest.json')
    require(manifest.get('schema') == 'tenhou-observable-decisions-v1', 'Unsupported corpus schema')
    records = [r for r in manifest['games'] if r['split'] == 'train']
    require(bool(records), 'No training games')
    ids = [r['id'] for r in records]
    require(len(set(ids)) == len(ids), 'Duplicate training game ID')
    for r in records:
        require(Path(r['id']).name == r['id'] and '/' not in r['id'] and '\\' not in r['id'], 'Unsafe game ID')
        require(r['id'][:8].isdigit() and r['samples'] > 0, 'Invalid date or sample count')
        require(manifest['date_split'][r['id'][:8]] == 'train', 'Split/date disagreement')
    return manifest, records


def mark_view(view, indices):
    """Only a restricted view is accepted; no environment, outcome or label input."""
    require(len(view.melds) == len(view.meld_opened) == 4, 'Missing public meld-open metadata')
    for melds, opened in zip(view.melds, view.meld_opened):
        require(len(melds) == len(opened), 'Meld/open metadata lengths disagree')
        require(all(isinstance(x, (bool, np.bool_)) for x in opened), 'Open flags must be boolean')
    require(0 <= view.player_id < 4 and 1 <= view.kyoku_number <= 4, 'Invalid public seat/kyoku')
    require(0 <= view.round_wind <= 3 and len(view.scores) == len(view.riichi_declared) == 4, 'Invalid public match state')
    require(all(0 <= i < len(view.candidates) for i in indices), 'Invalid candidate index')
    kinds = {view.candidates[i].kind for i in indices}
    call_pass = 'pass' in kinds and bool(kinds & {'chi', 'pon'})
    opponents = [p for p in range(4) if p != view.player_id]
    open_threats = sum(any(view.meld_opened[p]) and not view.riichi_declared[p] for p in opponents)
    late = view.round_wind >= 2 or (view.round_wind == 1 and view.kyoku_number >= 3)
    flag = int(call_pass) | (int(open_threats > 0) << 1) | (int(late) << 2)
    scores = list(view.scores)
    ranking = sorted(range(4), key=lambda p: (-scores[p], p))
    own_rank = ranking.index(view.player_id)
    ahead = scores[ranking[own_rank - 1]] - scores[view.player_id] if own_rank else 0
    return dict(flags=flag, round_wind=view.round_wind, kyoku=view.kyoku_number,
                own_open=int(any(view.meld_opened[view.player_id])),
                own_riichi=int(view.riichi_declared[view.player_id]),
                open_unriichi_opponents=open_threats,
                riichi_opponents=sum(view.riichi_declared[p] for p in opponents),
                score_rank=own_rank + 1, gap_to_leader=max(scores) - scores[view.player_id],
                gap_to_rank_ahead=ahead)


def decision_signature(tiles, state, actions, label, kind):
    """Content identity is independent of response-window enumeration order."""
    digest = hashlib.sha256()
    digest.update(np.asarray([len(actions), label, kind], dtype='<i8').tobytes())
    for array in (tiles, state, actions):
        digest.update(np.asarray(array, dtype='<f2', order='C').tobytes())
    return digest.digest()


def label_game(job):
    data, record, target = job
    data, target = Path(data), Path(target)
    # These imports define the existing encoder/referee; no model is constructed.
    from full_policy import encode
    from tenhou_pipeline import validate_shard
    from tenhou_replay import replay_game

    raw = data / 'raw' / (record['id'] + '.xml')
    shard = data / 'shards' / (record['id'] + '.npz')
    require(sha(raw) == record['raw_sha256'], f'Raw checksum mismatch: {raw}')
    require(sha(shard) == record['shard_sha256'], f'Shard checksum mismatch: {shard}')
    with np.load(shard, allow_pickle=False) as archive:
        source = {k: archive[k] for k in ('tiles', 'global_state', 'actions', 'offsets', 'labels', 'kinds')}
    validate_shard(source)
    require(len(source['labels']) == record['samples'], 'Manifest sample count mismatch')
    marks = [None] * record['samples']
    matches = defaultdict(deque)
    for i in range(record['samples']):
        lo, hi = source['offsets'][i:i+2]
        key = decision_signature(source['tiles'][i], source['global_state'][i], source['actions'][lo:hi],
                                 int(source['labels'][i]), int(source['kinds'][i]))
        matches[key].append(i)
    duplicate_fingerprints = sum(len(rows)-1 for rows in matches.values())
    marks_by_signature = {}
    replay_order = np.full(record['samples'], -1, dtype=np.int32)
    observed = 0

    def observe(_environment, view, encoded, label, kind):
        nonlocal observed
        key = decision_signature(encoded.tiles, encoded.global_state, encoded.actions, label, KINDS.index(kind))
        require(key in matches and bool(matches[key]),
                f'{record["id"]} replay observation {observed}: no unused exact state/candidate/label identity')
        i = matches[key].popleft()
        lo, hi = source['offsets'][i:i+2]
        for name, actual, expected in (
            ('tiles', encoded.tiles, source['tiles'][i]),
            ('state', encoded.global_state, source['global_state'][i]),
            ('candidates', encoded.actions, source['actions'][lo:hi]),
        ):
            actual = np.asarray(actual, dtype=np.float16)
            require(actual.shape == expected.shape,
                    f'{record["id"]} decision {i}: {name} shape mismatch')
            if not np.array_equal(actual, expected):
                differences = np.argwhere(actual != expected)[:8]
                details = [(at.tolist(), float(actual[tuple(at)]), float(expected[tuple(at)])) for at in differences]
                raise ValueError(f'{record["id"]} decision {i}: {name} identity mismatch (replay, shard): {details}')
        require(label == int(source['labels'][i]) and KINDS.index(kind) == int(source['kinds'][i]),
                f'{record["id"]} decision {i}: label/index mismatch')
        marker = mark_view(view, encoded.indices)
        if key in marks_by_signature:
            require(marker == marks_by_signature[key], 'Identical shard rows have ambiguous public context; cannot align safely')
        marks_by_signature[key] = marker
        marks[i] = marker
        replay_order[i] = observed
        observed += 1

    samples, labels, kinds, audit = replay_game(raw, sample_encoder=encode, sample_observer=observe)
    require(len(samples) == observed == record['samples'] and all(m is not None for m in marks)
            and not any(matches.values()), 'Replay coverage mismatch')
    require(audit == record['round_audit'], 'Recorded round audit changed')
    del samples, labels, kinds
    require(sha(raw) == record['raw_sha256'] and sha(shard) == record['shard_sha256'], 'Corpus changed during replay')
    payload = {key: np.asarray([m[key] for m in marks], dtype=np.int32 if key.startswith('gap_') else np.uint8)
               for key in marks[0]}
    payload['decision_index'] = np.arange(len(marks), dtype=np.uint32)
    payload['replay_order_index'] = replay_order
    payload['kinds'] = source['kinds'].astype(np.uint8)
    payload['labels'] = source['labels'].astype(np.int16)
    with target.open('xb') as stream:
        np.savez_compressed(stream, **payload)
    joint = np.zeros((len(KINDS), 8), dtype=np.int64)
    np.add.at(joint, (payload['kinds'], payload['flags']), 1)
    rounds = np.zeros((4, 4), dtype=np.int64)
    np.add.at(rounds, (payload['round_wind'], payload['kyoku']-1), 1)
    return dict(id=record['id'], date=record['id'][:8], split='train', samples=len(marks),
                source_raw_sha256=record['raw_sha256'], source_shard_sha256=record['shard_sha256'],
                sidecar=target.name, sidecar_sha256=sha(target), replay_identity_verified=True,
                reordered_decisions=int(np.count_nonzero(replay_order != np.arange(len(marks)))),
                duplicate_fingerprint_rows=duplicate_fingerprints,
                public_round_counts=rounds.tolist(),
                kind_mask_counts=joint.tolist())


def describe_counts(joint):
    joint = np.asarray(joint, dtype=np.int64)
    masks = joint.sum(0)
    total = int(masks.sum())
    layer = {tag: int(sum(masks[m] for m in range(8) if m & (1 << i))) for i, tag in enumerate(TAGS)}
    pairwise = {f'{a}&{b}': int(sum(masks[m] for m in range(8) if m & (1 << i) and m & (1 << j)))
                for i, a in enumerate(TAGS) for j, b in enumerate(TAGS) if i < j}
    return dict(samples=total, layer_counts=layer,
                layer_fractions={k: n / total if total else None for k, n in layer.items()},
                critical_union=int(masks[1:].sum()), no_critical=int(masks[0]),
                mutually_exclusive_masks={str(m): int(n) for m, n in enumerate(masks)},
                pairwise_intersections=pairwise, triple_intersection=int(masks[7]),
                by_label_kind={k: {str(m): int(n) for m, n in enumerate(joint[i])} for i, k in enumerate(KINDS)})


def build(args):
    data = args.data.resolve()
    corpus, records = training_records(data)
    manifest_hash = sha(data / 'dataset_manifest.json')
    out = new_output(args.out)
    (out / 'sidecars').mkdir()
    from env_adapter import ENGINE_VERSION, RULE_FLAGS
    require(corpus['engine'] == ENGINE_VERSION and corpus['rule_flags'] == RULE_FLAGS, 'Corpus engine/rules differ from current replay')
    source_paths = [Path(__file__), ROOT/'tenhou_replay.py', ROOT/'full_policy.py', ROOT/'env_adapter.py', ROOT/'tenhou_pipeline.py']
    sources = {str(p.resolve()): sha(p) for p in source_paths}
    manifest = dict(schema=SCHEMA, completed=False, training=False, new_policy_matches=False,
                    source_data=str(data), source_manifest_sha256=manifest_hash,
                    source_files_sha256=sources, engine=ENGINE_VERSION, rule_flags=RULE_FLAGS,
                    marker_inputs='restricted player view and encoded legal candidates only',
                    kyoku_source='persistent public Observation.kyoku_index + 1; never default from transient events',
                    alignment='exact float16 state/candidates plus label/kind content identities; restore original shard indices; ambiguous duplicate contexts rejected',
                    future_information='raw replay uses referee reconstruction/outcome checks; flags never receive these',
                    tags=dict(call_pass='both pass and chi/pon retained legal candidates',
                              open_unriichi_threat='at least one opponent has an OPEN meld and has not declared riichi',
                              south3_or_later='South 3/4 or any West/North round; a context, not a known final round'),
                    masks='bit0 call_pass; bit1 open_unriichi_threat; bit2 south3_or_later; keep overlaps',
                    tag_exclusions='no outcome, final rank, opponent hidden hand, future wall, or human action label',
                    original_split_unchanged=True, processed_split='train', games=[])
    write_json(out/'manifest.json', manifest)
    started = time.monotonic()
    jobs = [(str(data), r, str(out/'sidecars'/(r['id']+'.npz'))) for r in records]
    completed = []
    if args.workers == 1:
        for job in jobs:
            completed.append(label_game(job))
            if len(completed) % 8 == 0 or len(completed) == len(jobs):
                print(f'Train replay labels {len(completed)}/{len(jobs)}; {time.monotonic()-started:.1f}s', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(label_game, job) for job in jobs]
            try:
                for future in as_completed(futures):
                    completed.append(future.result())
                    if len(completed) % 8 == 0 or len(completed) == len(jobs):
                        write_json(out/'progress.json', dict(completed=len(completed), total=len(jobs), training=False))
                        print(f'Train replay labels {len(completed)}/{len(jobs)}; {time.monotonic()-started:.1f}s', flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    lookup = {r['id']: r for r in completed}
    manifest['games'] = [lookup[r['id']] for r in records]
    joint = sum((np.asarray(r['kind_mask_counts'], dtype=np.int64) for r in completed), np.zeros((12, 8), dtype=np.int64))
    coverage = describe_counts(joint)
    public_rounds = sum((np.asarray(r['public_round_counts']) for r in completed), np.zeros((4, 4), dtype=np.int64))
    coverage['by_public_round'] = {f'{wind}_{number}': int(public_rounds[w, number-1])
                                  for w, wind in enumerate(('East', 'South', 'West', 'North')) for number in range(1, 5)}
    expected_late = int(public_rounds[1, 2:].sum() + public_rounds[2:].sum())
    require(coverage['layer_counts']['south3_or_later'] == expected_late, 'Public round / late context disagreement')
    coverage['games_with_layer'] = {tag: sum(any(np.asarray(r['kind_mask_counts'])[:, m].sum() for m in range(8) if m & (1 << i))
                                                for r in completed) for i, tag in enumerate(TAGS)}
    coverage['by_date'] = {date: describe_counts(sum((np.asarray(r['kind_mask_counts']) for r in completed if r['date'] == date),
                                                       np.zeros((12, 8), dtype=np.int64))) for date in sorted({r['date'] for r in completed})}
    require(coverage['samples'] == sum(r['samples'] for r in records), 'Incomplete training coverage')
    require(sha(data/'dataset_manifest.json') == manifest_hash, 'Source manifest changed')
    require(all(sha(p) == digest for p, digest in sources.items()), 'Preparation source changed')
    manifest.update(completed=True, elapsed_seconds=time.monotonic()-started,
                    training_samples=coverage['samples'], training_games=len(records))
    write_json(out/'coverage.json', coverage)
    lines = ['# Training context coverage', '', f'Games: {len(records)}; decisions: {coverage["samples"]}.', '',
             '| Layer | Decisions | Fraction | Games with layer |', '|---|---:|---:|---:|']
    for tag in TAGS:
        lines.append(f'| {tag} | {coverage["layer_counts"][tag]} | {coverage["layer_fractions"][tag]:.2%} | {coverage["games_with_layer"][tag]} |')
    lines += ['', 'Bits: bit0=call/pass, bit1=open unriichi opponent, bit2=South3 or later.', '',
              '| Exact overlap mask | Decisions |', '|---|---:|']
    lines += [f'| {mask:03b} | {coverage["mutually_exclusive_masks"][str(mask)]} |' for mask in range(8)]
    lines += ['', 'Layer totals overlap; use the critical union or exact masks for disjoint counts.',
              'coverage.json also contains pairwise/triple intersections and per-date/per-label-kind tables.',
              'Detailed per-game counts and source identity checks are in manifest.json.']
    (out/'coverage.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    write_json(out/'manifest.json', manifest)
    print(json.dumps({k: v for k, v in coverage.items() if k not in ('by_label_kind', 'by_date')}, ensure_ascii=False, indent=2))
    print('Saved train-only labels:', out, flush=True)


def load_index(labels):
    labels = Path(labels).resolve()
    manifest = read_json(labels/'manifest.json')
    require(manifest.get('schema') == SCHEMA and manifest.get('completed'),
            'Incomplete or unsupported sidecar manifest; regenerate labels with schema v2 (persistent public kyoku)')
    data = Path(manifest['source_data'])
    require(sha(data/'dataset_manifest.json') == manifest['source_manifest_sha256'], 'Source manifest hash changed')
    _, original = training_records(data)
    require([r['id'] for r in original] == [r['id'] for r in manifest['games']], 'Training identities/order changed')
    kinds, flags, dates, offsets = [], [], [], [0]
    date_names = sorted({r['date'] for r in manifest['games']})
    for record, raw_record in zip(manifest['games'], original):
        require(record['split'] == 'train' and record['replay_identity_verified'], 'Nontraining or unverified record')
        path = labels/'sidecars'/record['sidecar']
        require(path.parent == labels/'sidecars' and sha(path) == record['sidecar_sha256'], 'Sidecar path/hash mismatch')
        require(record['source_shard_sha256'] == raw_record['shard_sha256'], 'Source shard identity changed')
        require(record['samples'] == raw_record['samples']
                and record['source_raw_sha256'] == raw_record['raw_sha256'], 'Source raw/count identity changed')
        with np.load(path, allow_pickle=False) as sidecar:
            n = record['samples']
            require(np.array_equal(sidecar['decision_index'], np.arange(n)), 'Decision index mismatch')
            k, f = sidecar['kinds'].copy(), sidecar['flags'].copy()
            wind, number = sidecar['round_wind'], sidecar['kyoku']
            require(wind.shape == number.shape == (n,) and (wind <= 3).all()
                    and (number >= 1).all() and (number <= 4).all(), 'Invalid public round fields')
            late = (wind >= 2) | ((wind == 1) & (number >= 3))
            require(np.array_equal((f & 4) > 0, late), 'Late flag / public round mismatch')
            require(k.shape == f.shape == (n,) and k.dtype.kind in 'iu' and f.dtype.kind in 'iu'
                    and (k >= 0).all() and (k < 12).all() and (f >= 0).all() and (f < 8).all(), 'Invalid sidecar values')
        kinds.append(k); flags.append(f)
        dates.append(np.full(n, date_names.index(record['date']), dtype=np.uint16))
        offsets.append(offsets[-1] + n)
    return manifest, np.concatenate(kinds), np.concatenate(flags), np.concatenate(dates), np.asarray(offsets), date_names


def base_epoch(offsets, rng, batch_size):
    """Consume RNG exactly like eight-game array_batches plus suit augmentation."""
    require(batch_size >= 1 and len(offsets) >= 2 and offsets[0] == 0
            and (np.diff(offsets) > 0).all(), 'Invalid batch size or game offsets')
    order = np.arange(len(offsets)-1)
    rng.shuffle(order)
    indices, sizes, suits = [], [], []
    for start in range(0, len(order), 8):
        group = order[start:start+8]
        batch_order = np.concatenate([np.arange(offsets[g], offsets[g+1], dtype=np.int64) for g in group])
        rng.shuffle(batch_order)
        for pos in range(0, len(batch_order), batch_size):
            selected = batch_order[pos:pos+batch_size]
            indices.append(selected)
            sizes.append(len(selected))
            suits.append(rng.permutation(3))
    return np.concatenate(indices), np.asarray(sizes, dtype=np.int32), np.asarray(suits, dtype=np.uint8)


def capped_quotas(capacities, budget, rng):
    capacities = np.asarray(capacities, dtype=np.int64)
    require((capacities >= 0).all() and budget >= 0 and budget <= int(capacities.sum()), 'Invalid cell quota budget')
    quotas = np.zeros_like(capacities)
    left = budget
    while left:
        active = np.flatnonzero(quotas < capacities)
        require(len(active) > 0, 'Insufficient cell capacity')
        share = left // len(active)
        if not share:
            chosen = rng.permutation(active)[:left]
            quotas[chosen] += 1
            break
        increment = np.minimum(capacities[active] - quotas[active], share)
        quotas[active] += increment
        left -= int(increment.sum())
    return quotas


def index_groups(values):
    """Group integer keys in O(N log N) time and O(N) memory, once per pass."""
    order = np.argsort(values, kind='stable')
    keys, starts = np.unique(values[order], return_index=True)
    return {int(key): group for key, group in zip(keys, np.split(order, starts[1:]))}


def balanced_indices(a, kinds, flags, dates, rng, ratio=.3, minimum=32, max_repeat=3, pools=None):
    """Replace slots only within date x human-label-kind; cap each ID repetition."""
    require(0 <= ratio < 1 and minimum >= 1 and max_repeat >= 1, 'Invalid sampling configuration')
    n = len(kinds)
    require(n > 0 and kinds.shape == flags.shape == dates.shape
            and (kinds >= 0).all() and (kinds < 12).all()
            and (flags >= 0).all() and (flags < 8).all() and (dates >= 0).all(), 'Invalid sampling arrays')
    require(len(a) == n and np.array_equal(np.bincount(a, minlength=n), np.ones(n, dtype=int)), 'A must visit each ID once')
    b = a.copy()
    stats = []
    bucket_keys = dates.astype(np.int64)*len(KINDS) + kinds
    pools = pools if pools is not None else index_groups(bucket_keys*8 + flags)
    kept = np.ones(n, dtype=bool)
    for bucket, positions in index_groups(bucket_keys[a]).items():
        day, kind = divmod(bucket, len(KINDS))
        cells = [pools.get(bucket*8 + mask, np.empty(0, dtype=np.int64)) for mask in range(1, 8)]
        eligible = [i for i, cell in enumerate(cells) if len(cell) >= minimum]
        requested = int(math.floor(ratio * len(positions)))
        # Conservative bound remains feasible even if every eligible ID is retained.
        budget = min(requested, (max_repeat-1)*sum(len(cells[i]) for i in eligible))
        selected = rng.permutation(positions)[:budget]
        kept[a[selected]] = False
        capacities = [max_repeat*len(cells[i]) - int(kept[cells[i]].sum()) for i in eligible]
        quotas = capped_quotas(capacities, budget, rng)
        draws = []
        for i, quota in zip(eligible, quotas):
            if not quota:
                continue
            pool = cells[i]
            tickets = np.repeat(pool, max_repeat - kept[pool].astype(np.int64))
            draws.append(rng.permutation(tickets)[:quota])
        if budget:
            replacement = np.concatenate(draws)
            rng.shuffle(replacement)
            b[selected] = replacement
        stats.append(dict(date_index=int(day), kind=KINDS[int(kind)], slots=len(positions),
                          requested_boost=requested, allocated_boost=budget,
                          eligible_masks=[i+1 for i in eligible], quotas=[int(x) for x in quotas]))
    require(np.array_equal(kinds[a], kinds[b]), 'Per-slot label class changed')
    require(np.array_equal(dates[a], dates[b]), 'Per-slot date changed')
    counts = np.bincount(b, minlength=n)
    require(int(counts.max()) <= max_repeat, 'Individual sample repetition cap violated')
    return b, stats


def schedule_audit(indices, kinds, flags):
    counts = np.bincount(indices, minlength=len(kinds))
    joint = np.zeros((12, 8), dtype=np.int64)
    np.add.at(joint, (kinds[indices], flags[indices]), 1)
    return dict(draws=len(indices), unique_samples=int(np.count_nonzero(counts)),
                max_individual_repetitions=int(counts.max()),
                repetition_histogram={str(i): int((counts == i).sum()) for i in np.unique(counts)},
                exposure_ess=float(len(indices)**2 / np.square(counts.astype(float)).sum()),
                coverage=describe_counts(joint))


def plan(args):
    manifest, kinds, flags, dates, offsets, date_names = load_index(args.labels)
    reference = read_json(args.reference_report)
    require(reference['config']['dataset_manifest_sha256'] == manifest['source_manifest_sha256'], 'Reference training corpus differs')
    checkpoint_hash = sha(args.checkpoint)
    out = new_output(args.out)
    protocol = dict(schema='context-sampling-ab-plan-v1', completed=False, training=False,
        labels_manifest_sha256=sha(args.labels/'manifest.json'), source_manifest_sha256=manifest['source_manifest_sha256'],
        initial_checkpoint=str(args.checkpoint.resolve()), initial_checkpoint_sha256=checkpoint_hash,
        reference_report_sha256=sha(args.reference_report), class_weights=reference['config']['class_weights'],
        epochs=args.epochs, seeds=args.seeds, batch_size=args.batch_size, boost_ratio=args.boost_ratio,
        min_cell_samples=args.min_cell, max_individual_repeats_per_epoch=args.max_repeat,
        A='original eight-game order; every training decision once per epoch; original augmentation RNG consumption',
        B=f'same slots/date/label class/batch boundaries/suit permutations; replace up to {args.boost_ratio:.1%} per date x kind',
        critical_selection='equal quotas over supported nonzero exact overlap masks, capped by per-ID capacity; uniform capacity tickets within cell',
        overlap_policy='each sample belongs to exactly one 3-bit overlap cell; never independently add three layer weights',
        sparse_policy='cells below min-cell never boosted but remain in original component; insufficient capacity falls back to A slots',
        exposure_ess_interpretation='(total draws)^2 / sum(per-ID counts^2); exposure concentration only, not independent games or statistical precision',
        untouched_reference='retain frozen v5 as an additional evaluation reference; primary treatment contrast is B minus A',
        fairness=['same v5 bytes, architecture, fixed update count and batch sizes',
                  'same per-slot label kind and source date, same class weights, same CE objective',
                  'same augmentation per batch, separate RNG for B replacement',
                  'identical optimizer initialization, LR schedule by update, weight decay, clipping and hardware precision',
                  'no risk/value losses; no validation/test/gold training or resampling',
                  'fixed final update checkpoint primary; validation metrics diagnostic only unless common selection rule preregistered',
                  'same future frozen opponents, paired unseen evaluation seeds and seats; include training-seed uncertainty'],
        implementation_status='INDEX PREPARATION ONLY. Existing trainer does not consume these schedules yet; no trainer is changed.',
        date_names=date_names, sample_mapping=[dict(game_id=r['id'],start=int(offsets[i]),end=int(offsets[i+1])) for i,r in enumerate(manifest['games'])],
        dry_run_audits=[])
    write_json(out/'protocol.json', protocol)
    pools = index_groups((dates.astype(np.int64)*len(KINDS) + kinds)*8 + flags)
    for seed in args.seeds:
        order_rng = np.random.default_rng(seed)
        boost_rng = np.random.default_rng(np.random.SeedSequence([seed, 0xB123]))
        for epoch in range(1, args.epochs+1):
            a, sizes, suits = base_epoch(offsets, order_rng, args.batch_size)
            b, allocation = balanced_indices(a, kinds, flags, dates, boost_rng,
                args.boost_ratio, args.min_cell, args.max_repeat, pools=pools)
            audit = dict(seed=seed, epoch=epoch, steps=len(sizes),
                         common_batch_sizes_sha256=hashlib.sha256(sizes.tobytes()).hexdigest(),
                         common_suit_permutations_sha256=hashlib.sha256(suits.tobytes()).hexdigest(),
                         per_slot_kind_equal=True, per_slot_date_equal=True,
                         A=schedule_audit(a,kinds,flags), B=schedule_audit(b,kinds,flags),
                         requested_boost=sum(x['requested_boost'] for x in allocation),
                         allocated_boost=sum(x['allocated_boost'] for x in allocation),
                         actual_changed_ids=int(np.count_nonzero(a != b)), allocation=allocation)
            audit['allocated_boost_fraction'] = audit['allocated_boost']/len(a)
            if args.save_indices:
                target = out/f'indices_seed{seed}_epoch{epoch}.npz'
                with target.open('xb') as stream:
                    np.savez_compressed(stream, A=a.astype(np.uint32), B=b.astype(np.uint32),
                                        batch_sizes=sizes,suit_permutations=suits)
                audit['index_file']=target.name; audit['index_sha256']=sha(target)
            protocol['dry_run_audits'].append(audit)
            print(f'Index-only seed={seed} epoch={epoch}: steps={len(sizes)}, boost={audit["allocated_boost_fraction"]:.3%}, B unique={audit["B"]["unique_samples"]}, max repeats={audit["B"]["max_individual_repetitions"]}',flush=True)
    require(sha(args.checkpoint) == checkpoint_hash, 'Initial checkpoint changed')
    protocol['completed'] = True
    write_json(out/'protocol.json',protocol)
    lines = ['# A/B preparation only', '', 'No training, optimization or model inference was run.',
             '', f'Training games: {len(manifest["games"])}; decisions: {len(kinds)}.',
             'A follows the original eight-game shuffle and augmentation RNG. B preserves the same kind/date at every slot.',
             f'The effective {args.boost_ratio:.1%} share may be smaller because unsupported/sparse cells fall back to A.',
             'No existing trainer accepts this index format yet; implement and equivalence-test its index loader before any training.',
             '', '## Dry-run audits', '', '| Seed | Epoch | Steps | B boost | B unique | Max repeat |', '|---|---|---|---|---|---|']
    for a in protocol['dry_run_audits']:
        lines.append(f'| {a["seed"]} | {a["epoch"]} | {a["steps"]} | {a["allocated_boost_fraction"]:.2%} | {a["B"]["unique_samples"]} | {a["B"]["max_individual_repetitions"]} |')
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved index-only A/B protocol:',out,flush=True)


def verify(args):
    manifest, kinds, flags, dates, offsets, names = load_index(args.labels)
    data = Path(manifest['source_data'])
    for record in manifest['games']:
        require(sha(data/'raw'/(record['id']+'.xml')) == record['source_raw_sha256'], 'Original raw corpus changed')
        require(sha(data/'shards'/(record['id']+'.npz')) == record['source_shard_sha256'], 'Original shard changed')
    print(f'Verified {len(manifest["games"])} train sidecars, {len(kinds)} identities; validation/test/gold unopened.',flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build',help='replay recorded TRAIN XML and write aligned public-context sidecars')
    b.add_argument('--data',type=Path,default=ROOT/'tenhou_data_v2')
    b.add_argument('--out',type=Path,required=True)
    b.add_argument('--workers',type=int,default=2)
    v=sub.add_parser('verify',help='verify train sidecars and original train-only source hashes')
    v.add_argument('--labels',type=Path,required=True)
    q=sub.add_parser('plan',help='draw and audit A/B integer-index schedules; never optimize')
    q.add_argument('--labels',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True)
    q.add_argument('--reference-report',type=Path,default=ROOT/'tenhou_imitation_v5/report.json')
    q.add_argument('--checkpoint',type=Path,default=ROOT/'v5_vs_v4B_20261023_053621_128/checkpoints/v5.pth')
    q.add_argument('--seeds',type=int,nargs='+',default=[20261025,20261026,20261027])
    q.add_argument('--epochs',type=int,default=2,help='index simulation only, not training epochs executed')
    q.add_argument('--batch-size',type=int,default=256)
    q.add_argument('--boost-ratio',type=float,default=.3)
    q.add_argument('--min-cell',type=int,default=32)
    q.add_argument('--max-repeat',type=int,default=3)
    q.add_argument('--save-indices',action='store_true',help='save replayable A/B index files, not tensors or weights')
    args=p.parse_args(argv)
    if args.command=='build':
        require(args.workers>=1,'workers must be >=1')
        build(args)
    elif args.command=='verify':
        verify(args)
    else:
        require(args.epochs>=1 and args.batch_size>=1 and args.min_cell>=1 and args.max_repeat>=1,'Invalid positive integer option')
        require(0<=args.boost_ratio<1,'boost-ratio must be in [0,1)')
        require(len(set(args.seeds))==len(args.seeds) and all(s>=0 for s in args.seeds),'Seeds must be unique and nonnegative')
        plan(args)


if __name__=='__main__':
    main()
