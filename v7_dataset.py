"""v7 dataset builder & PyTorch loader from verified Tenhou Houou XML replays.

Reuses tenhou_replay.replay_game without modifying any legacy v6/E7 files.
Stores exact causal public event streams via lossless per-round prefix indexing,
alongside ground-truth opponent belief labels (tenpai, legal ron waits, ron
point buckets, concealed hand tile counts) and value targets (final hanchan
rank, round score delta).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from env_adapter import public_history
from tenhou_replay import replay_game
from riichienv import Conditions, HandEvaluator
from v6_policy import FEATURE_V1, FEATURE_V2, derive_actions
from v6_public_context import encode_public
from v7_features import EVENT_DIM, GLOBAL_SIZE, MAX_EVENTS, TILE_CHANNELS, encode_v7, relativize_events

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / 'tenhou_data_5000' / 'dataset_manifest.json'
RAW_DIR = ROOT / 'tenhou_data_5000' / 'raw'
DEFAULT_OUT = ROOT / 'v7_data'

RON_BUCKET_THRESHOLDS = (2000, 4000, 8000, 12000)
NUM_RON_BUCKETS = 6  # 0=none, 1=<=2k, 2=2k-4k, 3=4k-8k, 4=8k-12k, 5=>12k


def score_to_ron_bucket(score):
    if score <= 0:
        return 0
    for idx, limit in enumerate(RON_BUCKET_THRESHOLDS, start=1):
        if score <= limit:
            return idx
    return 5


def compute_opponent_beliefs(env, pid):
    """Extract exact ground-truth opponent belief targets from true RiichiEnv state.

    Called ONLY offline during training dataset extraction; never during online play.
    Returns:
      opp_tenpai:      (3,) uint8
      opp_ron_waits:   (3, 34) uint8 (1 iff opponent can legally ron tile type t)
      opp_ron_bucket:  (3,) uint8 (0..5)
      opp_hand_counts: (3, 34) uint8 (0..4 concealed tile counts)
    """
    opp_tenpai = np.zeros((3,), dtype=np.uint8)
    opp_ron_waits = np.zeros((3, 34), dtype=np.uint8)
    opp_ron_bucket = np.zeros((3,), dtype=np.uint8)
    opp_hand_counts = np.zeros((3, 34), dtype=np.uint8)

    doras = list(env.dora_indicators)
    oya = int(env.oya)
    round_wind = int(env.round_wind)

    for rel in range(1, 4):
        opp = (pid + rel) % 4
        slot = rel - 1
        hand = list(env.hands[opp])
        melds = list(env.melds[opp])
        for tid in hand:
            opp_hand_counts[slot, tid // 4] += 1

        # Opponent concealed hand must be in waiting size (13 - 3 * num_melds)
        expected_len = 13 - 3 * len(melds)
        if len(hand) != expected_len:
            continue

        ev = HandEvaluator(hand, melds)
        if not ev.is_tenpai():
            continue
        opp_tenpai[slot] = 1

        waits = ev.get_waits()
        if not waits:
            continue

        # Permanent discard furiten: if ANY wait tile type is in opponent's own river
        river_types = {t // 4 for t in env.discards[opp]}
        if any(w in river_types for w in waits):
            continue

        cond = Conditions(
            tsumo=False,
            riichi=bool(env.riichi_declared[opp]),
            player_wind=(opp - oya) % 4,
            round_wind=round_wind,
        )
        ron_scores = []
        for w in waits:
            # Use 4*w + 1 (non-red copy) so we don't fabricate an akadora yaku/han
            res = ev.calc(win_tile=4 * w + 1, dora_indicators=doras, conditions=cond)
            if res.is_win and res.ron_agari > 0:
                opp_ron_waits[slot, w] = 1
                ron_scores.append(int(res.ron_agari))
        if ron_scores:
            opp_ron_bucket[slot] = score_to_ron_bucket(int(round(sum(ron_scores) / len(ron_scores))))

    return opp_tenpai, opp_ron_waits, opp_ron_bucket, opp_hand_counts


def extract_game_shard(xml_path):
    """Replay one Tenhou XML file and return a dict of compact numpy arrays."""
    v7_samples = []
    belief_rows = []
    round_indices = []
    round_start_scores = []
    current_round_id = [-1]
    prev_env = [None]

    def observer(env, view, x, label, kind):
        # Holding a reference to the previous round's RiichiEnv guarantees the
        # next round's newly constructed RiichiEnv cannot reuse its object identity.
        if env is not prev_env[0]:
            prev_env[0] = env
            current_round_id[0] += 1
            round_start_scores.append(tuple(int(s) for s in view.scores))
        round_indices.append(current_round_id[0])
        full_pub = public_history(env.mjai_log)
        v7_samples.append(encode_v7(view, full_public_events=full_pub))
        belief_rows.append(compute_opponent_beliefs(env, view.player_id))

    _base_samples, labels, kinds, audit = replay_game(xml_path, sample_encoder=encode_public, sample_observer=observer)
    samples = v7_samples
    n = len(samples)
    if n == 0:
        raise ValueError(f'No samples extracted from {xml_path}')

    # Final hanchan scores & ranks (same tie-break as tenhou_replay.py)
    final_scores = list(audit[-1]['scores'])
    top = max(range(4), key=lambda p: (final_scores[p], -p))
    final_scores[top] += audit[-1]['riichi_sticks'] * 1000
    rank_order = sorted(range(4), key=lambda p: (-final_scores[p], p))
    seat_to_rank = {seat: rank for rank, seat in enumerate(rank_order)}

    # Per-round score deltas: map each observed round_id to its audit entry
    # Note: a round with 0 multi-option decisions could exist theoretically; track via round_wind/scores
    # Safer: align by matching round_start_scores against audit transitions
    round_end_by_id = []
    if len(round_start_scores) == len(audit):
        round_end_by_id = [list(a['scores']) for a in audit]
    else:
        # Fallback: locate each observed round in audit by matching starting scores sequentially
        cursor = 0
        prev_scores = [25000, 25000, 25000, 25000]
        audit_starts = []
        for a in audit:
            audit_starts.append(tuple(prev_scores))
            prev_scores = list(a['scores'])
        for rs in round_start_scores:
            while cursor < len(audit_starts) - 1 and audit_starts[cursor] != rs:
                cursor += 1
            round_end_by_id.append(list(audit[cursor]['scores']))
            cursor = min(cursor + 1, len(audit) - 1)

    # Lossless per-round event stream deduplication
    num_rounds = current_round_id[0] + 1
    round_max_events = [np.zeros((0, EVENT_DIM), dtype=np.uint8) for _ in range(num_rounds)]
    for s, rid in zip(samples, round_indices):
        if len(s.abs_events) > len(round_max_events[rid]):
            round_max_events[rid] = s.abs_events

    round_offsets = np.zeros((num_rounds + 1,), dtype=np.int32)
    for rid, arr in enumerate(round_max_events):
        round_offsets[rid + 1] = round_offsets[rid] + len(arr)
    flat_events = (np.concatenate(round_max_events, axis=0)
                   if round_offsets[-1] > 0 else np.zeros((0, EVENT_DIM), dtype=np.uint8))

    ev_start = np.zeros((n,), dtype=np.int32)
    ev_end = np.zeros((n,), dtype=np.int32)
    pids = np.zeros((n,), dtype=np.uint8)
    final_ranks = np.zeros((n,), dtype=np.uint8)
    round_deltas = np.zeros((n,), dtype=np.float16)

    for i, (s, rid) in enumerate(zip(samples, round_indices)):
        st = int(round_offsets[rid])
        ln = len(s.abs_events)
        # Strict lossless verification
        if ln > 0 and not np.array_equal(flat_events[st:st + ln], s.abs_events):
            raise AssertionError(f'Event stream prefix mismatch in {xml_path} sample {i} round {rid}')
        ev_start[i] = st
        ev_end[i] = st + ln
        pid = s.player_id
        pids[i] = pid
        final_ranks[i] = seat_to_rank[pid]
        delta = (round_end_by_id[rid][pid] - round_start_scores[rid][pid]) / 10000.0
        round_deltas[i] = np.float16(delta)

    tiles = np.stack([s.tiles for s in samples]).astype(np.float16)
    global_state = np.stack([s.global_state for s in samples]).astype(np.float16)
    action_lens = [len(s.actions) for s in samples]
    action_offsets = np.zeros((n + 1,), dtype=np.int64)
    action_offsets[1:] = np.cumsum(action_lens)
    actions = np.concatenate([s.actions for s in samples], axis=0).astype(np.float16)

    opp_tenpai = np.stack([b[0] for b in belief_rows])
    opp_ron_waits = np.packbits(np.stack([b[1] for b in belief_rows]).reshape(n, -1), axis=1)
    opp_ron_bucket = np.stack([b[2] for b in belief_rows])
    opp_hand_counts = np.stack([b[3] for b in belief_rows])

    return {
        'tiles': tiles,
        'global_state': global_state,
        'actions': actions,
        'action_offsets': action_offsets,
        'labels': np.asarray(labels, dtype=np.int16),
        'pids': pids,
        'flat_events': flat_events,
        'ev_start': ev_start,
        'ev_end': ev_end,
        'opp_tenpai': opp_tenpai,
        'opp_ron_waits_packed': opp_ron_waits,
        'opp_ron_bucket': opp_ron_bucket,
        'opp_hand_counts': opp_hand_counts,
        'final_ranks': final_ranks,
        'round_deltas': round_deltas,
    }


def _build_one(args):
    game_id, split, xml_path, out_path = args
    if out_path.exists():
        with np.load(out_path, allow_pickle=False) as d:
            return game_id, split, int(len(d['labels'])), True
    data = extract_game_shard(xml_path)
    tmp = out_path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **data)
    tmp.replace(out_path)
    return game_id, split, int(len(data['labels'])), False


def build_dataset(out_dir=DEFAULT_OUT, train_limit=None, workers=4, splits=('train', 'validation', 'test')):
    manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf8'))
    out_dir = Path(out_dir)
    shards_dir = out_dir / 'shards'
    shards_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    train_seen = 0
    for g in manifest['games']:
        split = g['split']
        if split not in splits:
            continue
        if split == 'train' and train_limit is not None:
            if train_seen >= train_limit:
                continue
            train_seen += 1
        gid = g['id']
        tasks.append((gid, split, RAW_DIR / f'{gid}.xml', shards_dir / f'{gid}.npz'))

    t0 = time.perf_counter()
    results = []
    done = 0
    skipped = 0
    if workers <= 1:
        for task in tasks:
            res = _build_one(task)
            results.append(res)
            done += 1
            skipped += int(res[3])
            if done % 25 == 0 or done == len(tasks):
                dt = time.perf_counter() - t0
                print(f'[{done}/{len(tasks)}] elapsed={dt:.1f}s ({done/max(dt,1e-6):.1f} games/s) cached={skipped}', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_build_one, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                done += 1
                skipped += int(res[3])
                if done % 50 == 0 or done == len(tasks):
                    dt = time.perf_counter() - t0
                    print(f'[{done}/{len(tasks)}] elapsed={dt:.1f}s ({done/max(dt,1e-6):.1f} games/s) cached={skipped}', flush=True)

    # Preserve canonical manifest order
    by_id = {gid: (split, count) for gid, split, count, _ in results}
    index_games = []
    summary = {s: {'games': 0, 'samples': 0} for s in ('train', 'validation', 'test')}
    for g in manifest['games']:
        gid = g['id']
        if gid in by_id:
            split, count = by_id[gid]
            index_games.append({'id': gid, 'split': split, 'samples': count})
            summary[split]['games'] += 1
            summary[split]['samples'] += count

    out_manifest = {
        'schema': 'v7-dataset-v1',
        'source_manifest': str(MANIFEST_PATH),
        'tile_channels': TILE_CHANNELS,
        'global_size': GLOBAL_SIZE,
        'max_events': MAX_EVENTS,
        'event_dim': EVENT_DIM,
        'summary': summary,
        'games': index_games,
    }
    (out_dir / 'manifest.json').write_text(json.dumps(out_manifest, indent=2), encoding='utf8')
    print('BUILD COMPLETE:', json.dumps(summary), flush=True)
    return out_manifest


def list_split_games(data_dir, split, max_games=None):
    """Return list of (game_id, sample_count) for a split from manifest.json."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf8'))
    entries = [g for g in manifest['games'] if g['split'] == split]
    if max_games is not None:
        entries = entries[:max_games]
    if not entries:
        raise ValueError(f'No games found for split={split} in {data_dir}')
    return [(g['id'], int(g['samples'])) for g in entries]


class V7ShardDataset(Dataset):
    """RAM-efficient shard dataset for RTX 4060 local training.

    Loads compact shards into host RAM (250 games ≈ 450 MB in RAM) and
    reconstructs relative causal event sequences on the fly in O(L).
    """
    def __init__(self, data_dir, split, max_games=None, game_ids=None):
        data_dir = Path(data_dir)
        if game_ids is not None:
            ids = list(game_ids)
        else:
            ids = [gid for gid, _ in list_split_games(data_dir, split, max_games=max_games)]
        if not ids:
            raise ValueError(f'No games selected for split={split} in {data_dir}')

        self.shards = []
        self.cum_counts = [0]
        for gid in ids:
            path = data_dir / 'shards' / f'{gid}.npz'
            with np.load(path, allow_pickle=False) as d:
                shard = {k: d[k] for k in d.files}
            self.shards.append(shard)
            self.cum_counts.append(self.cum_counts[-1] + len(shard['labels']))
        self.cum_counts = np.asarray(self.cum_counts, dtype=np.int64)

    def __len__(self):
        return int(self.cum_counts[-1])

    def __getitem__(self, idx):
        shard_idx = int(np.searchsorted(self.cum_counts, idx, side='right') - 1)
        local = int(idx - self.cum_counts[shard_idx])
        s = self.shards[shard_idx]

        a0, a1 = int(s['action_offsets'][local]), int(s['action_offsets'][local + 1])
        e0, e1 = int(s['ev_start'][local]), int(s['ev_end'][local])
        pid = int(s['pids'][local])
        rel_events, event_mask = relativize_events(s['flat_events'][e0:e1], pid, MAX_EVENTS)
        ron_waits = np.unpackbits(s['opp_ron_waits_packed'][local])[:102].reshape(3, 34)

        return (
            s['tiles'][local].astype(np.float32),
            s['global_state'][local].astype(np.float32),
            rel_events,
            event_mask,
            s['actions'][a0:a1].astype(np.float32),
            int(s['labels'][local]),
            s['opp_tenpai'][local].astype(np.float32),
            ron_waits.astype(np.float32),
            s['opp_ron_bucket'][local].astype(np.int64),
            s['opp_hand_counts'][local].astype(np.int64),
            int(s['final_ranks'][local]),
            float(s['round_deltas'][local]),
        )


def collate_v7(batch):
    B = len(batch)
    max_a = max(len(item[4]) for item in batch)
    tiles = torch.from_numpy(np.stack([item[0] for item in batch]))
    global_state = torch.from_numpy(np.stack([item[1] for item in batch]))
    events = torch.from_numpy(np.stack([item[2] for item in batch])).long()
    event_mask = torch.from_numpy(np.stack([item[3] for item in batch]))

    actions_raw = np.zeros((B, max_a, 85), dtype=np.float32)
    action_mask = np.zeros((B, max_a), dtype=bool)
    for i, item in enumerate(batch):
        a = item[4]
        actions_raw[i, :len(a)] = a
        action_mask[i, :len(a)] = True
    actions_v1 = torch.from_numpy(actions_raw)
    action_mask_t = torch.from_numpy(action_mask)
    actions_v2, _ = derive_actions(actions_v1, action_mask_t, source_schema=FEATURE_V1, target_schema=FEATURE_V2)

    labels = torch.tensor([item[5] for item in batch], dtype=torch.long)
    opp_tenpai = torch.from_numpy(np.stack([item[6] for item in batch]))
    opp_ron_waits = torch.from_numpy(np.stack([item[7] for item in batch]))
    opp_ron_bucket = torch.from_numpy(np.stack([item[8] for item in batch]))
    opp_hand_counts = torch.from_numpy(np.stack([item[9] for item in batch]))
    final_ranks = torch.tensor([item[10] for item in batch], dtype=torch.long)
    round_deltas = torch.tensor([item[11] for item in batch], dtype=torch.float32)

    return {
        'tiles': tiles,
        'global_state': global_state,
        'events': events,
        'event_mask': event_mask,
        'actions': actions_v2,
        'action_mask': action_mask_t,
        'labels': labels,
        'opp_tenpai': opp_tenpai,
        'opp_ron_waits': opp_ron_waits,
        'opp_ron_bucket': opp_ron_bucket,
        'opp_hand_counts': opp_hand_counts,
        'final_ranks': final_ranks,
        'round_deltas': round_deltas,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--train-limit', type=int, default=None, help='Optional limit on train games for fast pilot')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    build_dataset(args.out, train_limit=args.train_limit, workers=args.workers)


if __name__ == '__main__':
    main()
