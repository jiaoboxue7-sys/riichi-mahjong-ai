"""v8 Selective Expert Iteration (Selective ExIt) & Calibration-Guarded Rank-Utility Fine-Tuning.

Breaks the 80.11% pure human imitation ceiling while strictly preserving belief calibration
(``tenpai_ece < 0.01``, ``wait_ece < 0.001``) and zero-leakage / seed triple-isolation:

  1. ``collect`` stage (Selective Critical-State Self-Play Collector):
     - Runs ``V8SequentialMIBSAgent`` in zero-leakage self-play strictly on isolated
       training seeds (``seed_base = 600000000``; hard assertion blocks ``>= 700000000``
       dev/validation/confirmation seed ranges).
     - Records ONLY high-value critical states where MIBS triggered and either produced
       an FWER-significant flip or exceeded ``min_abs_delta_q``, storing:
         * Observable ``(tiles, global_state, events, event_mask, actions_v1)``
         * Search-improved Boltzmann policy target ``pi_mibs`` & ``winner_slot``
         * Rao-Blackwellized search value ``search_q`` & realized round/match rank targets
     - Saves per-seed ``.npz`` shards with ``collect_progress.json`` for atomic ``--resume``.

  2. ``train`` stage (Calibration-Guarded KL-Anchored ExIt + AWR Fine-Tuner):
     - Initializes from ``best.pt`` and keeps a frozen ``ref_model`` prior anchor.
     - Freezes all 4 belief heads (``tenpai``, ``wait``, ``ron_bucket``, ``owner``) AND
       applies a belief-logit consistency anchor on interleaved ``v7_data`` replay batches
       so shared backbone representations never drift from the calibrated belief manifold.
     - Optimizes ``KL(pi_mibs || pi_theta) + lambda_awr * w_awr * CE(a*_mibs) + lambda_kl * KL(pi_ref || pi_theta)``
       plus rank/delta value supervision.
     - Runs ``fit_calibration_on_loader`` on validation and enforces the hard acceptance
       gate ``tenpai_ece < 0.01`` and ``wait_ece < 0.001`` before saving ``best.pt``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import env_adapter  # noqa: F401
from env_adapter import MatchAdapter
from play_match import match_result
from v6_policy import FEATURE_V1, FEATURE_V2, derive_actions
from v7_augment import augment_v7_batch
from v7_calibrate import calibration_sidecar_path, fit_calibration_on_loader
from v7_dataset import V7ShardDataset, collate_v7
from v7_mibs import RANK_UTILITY
from v7_model import load_v7_checkpoint, save_v7_checkpoint
from v8_fast_inference import V8FastSystem1Agent
from v8_micro_rollout import LockstepHybridRolloutController
from v8_sequential_mibs import SequentialMIBSConfig, V8SequentialMIBSAgent

EXIT_SEED_UPPER_LIMIT = 699_999_999  # Hard barrier below 720M dev & 800M/900M/950M/1000M eval seeds
BELIEF_HEAD_PREFIXES = (
    'tenpai_head.',
    'wait_opp_proj.',
    'wait_tile_proj.',
    'wait_head.',
    'ron_bucket_head.',
    'owner_head.',
)


def build_search_policy_target(
    prior_probs: np.ndarray,
    cand_evals: list[dict],
    sys1_slot: int,
    winner_slot: int,
    *,
    tau_distill: float = 0.045,
) -> np.ndarray:
    """Construct normalized search-improved policy target ``pi_mibs`` over all ``N`` legal slots."""
    n = len(prior_probs)
    p = np.maximum(np.asarray(prior_probs, dtype=np.float64), 1e-6)
    p = p / p.sum()
    if n <= 1 or not cand_evals:
        return p.astype(np.float32)

    sys1_q = next((ev['total_q'] for ev in cand_evals if ev['slot'] == sys1_slot), cand_evals[0]['total_q'])
    mult = np.ones((n,), dtype=np.float64)
    searched_slots = set()
    for ev in cand_evals:
        sl = int(ev['slot'])
        if 0 <= sl < n:
            searched_slots.add(sl)
            adv = float(ev['total_q']) - float(sys1_q)
            mult[sl] = math.exp(float(np.clip(adv / max(tau_distill, 1e-4), -4.0, 4.5)))

    # Unsearched low-prior tail must never leapfrog an explicitly searched candidate
    unsearched_mult = min(0.65, min((mult[s] for s in searched_slots), default=0.65))
    for sl in range(n):
        if sl not in searched_slots:
            mult[sl] = unsearched_mult

    target = p * mult
    if 0 <= winner_slot < n and winner_slot != sys1_slot:
        # When FWER gate explicitly confirmed a flip, ensure winner holds clear mode
        other_max = float(np.max(np.delete(target, winner_slot))) if n > 1 else 0.0
        if target[winner_slot] < 1.15 * other_max:
            target[winner_slot] = 1.15 * other_max
    target /= target.sum()
    return target.astype(np.float32)


def collect_exit_critical_states(
    checkpoint: Path,
    out_dir: Path,
    *,
    seeds: int = 32,
    seed_base: int = 600_000_000,
    seed_stride: int = 104_729,
    micro_rollout_ckpt: Path | None = None,
    only_flips: bool = False,
    min_abs_delta_q: float = 0.015,
    tau_distill: float = 0.045,
    particle_schedule: tuple[int, ...] = (4, 12, 32),
    tau_voi: float = 0.0108,
    resume: bool = True,
) -> dict:
    """Zero-leakage self-play collector saving critical MIBS states on isolated training seeds."""
    max_seed = seed_base + max(0, seeds - 1) * seed_stride
    if seed_base < 0 or max_seed > EXIT_SEED_UPPER_LIMIT:
        raise ValueError(
            f'Seed isolation violation: ExIt collection seeds [{seed_base}, {max_seed}] '
            f'must remain strictly <= {EXIT_SEED_UPPER_LIMIT} (disjoint from >=720M dev/eval seeds)!'
        )

    out_dir = Path(out_dir)
    shards_dir = out_dir / 'shards'
    shards_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / 'collect_progress.json'

    done_seeds: set[int] = set()
    summary_rows: list[dict] = []
    if resume and prog_path.is_file():
        saved_p = json.loads(prog_path.read_text(encoding='utf8'))
        done_seeds = set(int(s) for s in saved_p.get('done_seeds', []))
        summary_rows = list(saved_p.get('rows', []))

    rollout_ctrl = (
        LockstepHybridRolloutController(micro_rollout_ckpt, k_neural_plies=4, precision='fp16')
        if (micro_rollout_ckpt is not None and Path(micro_rollout_ckpt).is_file())
        else None
    )
    cfg = SequentialMIBSConfig(
        mode='mibs',
        gating_mode='voi',
        tau_voi=tau_voi,
        particle_schedule=particle_schedule,
        record_trace=True,
    )
    search_agent = V8SequentialMIBSAgent(
        checkpoint, config=cfg, precision='fp16', rollout_controller=rollout_ctrl
    )
    # Share the exact same GPU runner for the 3 fast System-1 self-play partners
    partner_sys1 = search_agent.sys1

    t0 = time.perf_counter()
    seed_list = [seed_base + i * seed_stride for i in range(seeds)]

    for s_num, seed in enumerate(seed_list, start=1):
        shard_path = shards_dir / f'exit_{seed}.npz'
        if seed in done_seeds and shard_path.is_file():
            continue

        tiles_list = []
        gstate_list = []
        events_list = []
        ev_mask_list = []
        actions_flat = []
        pi_flat = []
        act_offsets = [0]
        winner_slots = []
        flipped_flags = []
        search_qs = []
        prior_rank_utils = []
        round_deltas = []
        final_ranks = []

        flips_in_seed = 0
        trig_in_seed = 0

        # Rotate searcher across 4 seats on this training seed (pure self-play, zero external engine)
        for seat in range(4):
            game = MatchAdapter(seed)
            search_agent.reset_match(seat)
            pending_match_records = []
            cur_kyoku_start_score = int(game.env.scores()[seat])
            cur_kyoku_records = []
            prev_log_len = 0

            while not game.env.done():
                log = game.env.mjai_log
                # Detect kyoku boundary to backfill realized round_delta for previous kyoku's records
                for ev in log[prev_log_len:]:
                    if ev.get('type') == 'end_kyoku':
                        end_sc = int(game.env.scores()[seat])
                        r_delta = (end_sc - cur_kyoku_start_score) / 10000.0
                        for rec in cur_kyoku_records:
                            rec['round_delta'] = float(r_delta)
                            pending_match_records.append(rec)
                        cur_kyoku_records = []
                    elif ev.get('type') == 'start_kyoku' and 'scores' in ev:
                        cur_kyoku_start_score = int(ev['scores'][seat])
                prev_log_len = len(log)

                views = game.views()
                choices = {}
                for pid, view in views.items():
                    if pid == seat:
                        chosen_idx = search_agent.choose(view, log)
                        choices[pid] = chosen_idx
                        tr = search_agent.last_trace
                        if tr is not None:
                            trig_in_seed += 1
                            enc = search_agent.sys1.last_encoded
                            # Reconstruct prior probs from trace / re-eval info cleanly
                            cands = tr['candidates']
                            max_dq = max((abs(c.get('delta_q', 0.0)) for c in cands if c['m_idx'] != 0), default=0.0)
                            keep = bool(tr['flipped']) if only_flips else (bool(tr['flipped']) or max_dq >= min_abs_delta_q)
                            if keep and cands:
                                info_now = partner_sys1.runner.infer_system1(enc)
                                sys1_slot = next((s for s, idx in enumerate(enc.indices) if idx == tr['sys1_idx']), 0)
                                win_slot = next((s for s, idx in enumerate(enc.indices) if idx == tr['chosen_idx']), sys1_slot)
                                pi_t = build_search_policy_target(
                                    info_now.policy_probs, cands, sys1_slot, win_slot, tau_distill=tau_distill
                                )
                                win_q = next((c['total_q'] for c in cands if c['slot'] == win_slot), cands[0]['total_q'])
                                prior_ru = float(info_now.rank_prob @ RANK_UTILITY)
                                cur_kyoku_records.append({
                                    'tiles': enc.tiles.copy(),
                                    'gstate': enc.global_state.copy(),
                                    'events': enc.events.copy(),
                                    'ev_mask': enc.event_mask.copy(),
                                    'actions': enc.actions.copy(),
                                    'pi_target': pi_t,
                                    'winner_slot': int(win_slot),
                                    'flipped': int(bool(tr['flipped'])),
                                    'search_q': float(win_q),
                                    'prior_ru': prior_ru,
                                    'round_delta': 0.0,
                                })
                                flips_in_seed += int(bool(tr['flipped']))
                    else:
                        # Stateless zero-leakage System-1 self-play partner (don't pollute seat's incremental cache)
                        from v7_features import encode_v7
                        from env_adapter import public_history
                        p_enc = encode_v7(view, full_public_events=public_history(log))
                        choices[pid] = partner_sys1.runner.infer_system1(p_enc).chosen_index
                game.step(choices)

            # Flush any remaining records at game end
            end_sc = int(game.env.scores()[seat])
            r_delta = (end_sc - cur_kyoku_start_score) / 10000.0
            for rec in cur_kyoku_records:
                rec['round_delta'] = float(r_delta)
                pending_match_records.append(rec)

            res = match_result(game)
            f_rank0 = int(res['ranks'][seat]) - 1  # 0..3

            for rec in pending_match_records:
                tiles_list.append(rec['tiles'])
                gstate_list.append(rec['gstate'])
                events_list.append(rec['events'])
                ev_mask_list.append(rec['ev_mask'])
                actions_flat.append(rec['actions'])
                pi_flat.append(rec['pi_target'])
                act_offsets.append(act_offsets[-1] + len(rec['actions']))
                winner_slots.append(rec['winner_slot'])
                flipped_flags.append(rec['flipped'])
                search_qs.append(rec['search_q'])
                prior_rank_utils.append(rec['prior_ru'])
                round_deltas.append(rec['round_delta'])
                final_ranks.append(f_rank0)

        n_rec = len(winner_slots)
        np.savez_compressed(
            shard_path,
            tiles=(np.stack(tiles_list).astype(np.float16) if n_rec else np.zeros((0, 34, 24), dtype=np.float16)),
            global_state=(np.stack(gstate_list).astype(np.float32) if n_rec else np.zeros((0, 46), dtype=np.float32)),
            events=(np.stack(events_list).astype(np.uint8) if n_rec else np.zeros((0, 96, 7), dtype=np.uint8)),
            event_mask=(np.stack(ev_mask_list).astype(bool) if n_rec else np.zeros((0, 96), dtype=bool)),
            actions=(np.concatenate(actions_flat, axis=0).astype(np.float32) if n_rec else np.zeros((0, 85), dtype=np.float32)),
            pi_targets=(np.concatenate(pi_flat, axis=0).astype(np.float32) if n_rec else np.zeros((0,), dtype=np.float32)),
            action_offsets=np.asarray(act_offsets, dtype=np.int32),
            winner_slots=np.asarray(winner_slots, dtype=np.int64),
            flipped=np.asarray(flipped_flags, dtype=np.uint8),
            search_q=np.asarray(search_qs, dtype=np.float32),
            prior_rank_util=np.asarray(prior_rank_utils, dtype=np.float32),
            round_deltas=np.asarray(round_deltas, dtype=np.float32),
            final_ranks=np.asarray(final_ranks, dtype=np.int64),
        )
        done_seeds.add(seed)
        row = {'seed': seed, 'critical_samples': n_rec, 'triggered': trig_in_seed, 'flips': flips_in_seed}
        summary_rows.append(row)
        prog_payload = {
            'checkpoint': str(Path(checkpoint).resolve()),
            'seed_base': seed_base,
            'done_seeds': sorted(done_seeds),
            'total_critical_samples': int(sum(r['critical_samples'] for r in summary_rows)),
            'total_flips': int(sum(r['flips'] for r in summary_rows)),
            'rows': summary_rows,
        }
        prog_path.write_text(json.dumps(prog_payload, indent=2), encoding='utf8')
        print(f"[ExItCollect {s_num}/{len(seed_list)} seed={seed}] samples={n_rec} flips={flips_in_seed} "
              f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return json.loads(prog_path.read_text(encoding='utf8'))


class ExItBufferDataset(Dataset):
    """Loads collected Selective ExIt ``.npz`` shards for fine-tuning."""
    def __init__(self, buffer_dir: Path, awr_beta: float = 0.45):
        shards = sorted((Path(buffer_dir) / 'shards').glob('exit_*.npz'))
        if not shards:
            raise ValueError(f'No ExIt shards found in {Path(buffer_dir) / "shards"}')
        self.items = []
        for sp in shards:
            with np.load(sp, allow_pickle=False) as d:
                n = len(d['winner_slots'])
                if n == 0:
                    continue
                offs = d['action_offsets']
                for i in range(n):
                    a0, a1 = int(offs[i]), int(offs[i + 1])
                    f_rk = int(d['final_ranks'][i])
                    realized_u = float(RANK_UTILITY[f_rk])
                    prior_u = float(d['prior_rank_util'][i])
                    # Blend search advantage & realized match rank advantage for low-variance AWR
                    adv = 0.6 * (float(d['search_q'][i]) - prior_u) + 0.4 * (realized_u - prior_u)
                    w_awr = float(math.exp(np.clip(adv / max(awr_beta, 1e-3), -1.0, 2.0)))
                    self.items.append((
                        d['tiles'][i].astype(np.float32),
                        d['global_state'][i].astype(np.float32),
                        d['events'][i].astype(np.uint8),
                        d['event_mask'][i].astype(bool),
                        d['actions'][a0:a1].astype(np.float32),
                        d['pi_targets'][a0:a1].astype(np.float32),
                        int(d['winner_slots'][i]),
                        float(d['round_deltas'][i]),
                        f_rk,
                        w_awr,
                    ))
        if not self.items:
            raise ValueError(f'ExIt shards in {buffer_dir} contain 0 critical samples')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def collate_exit(batch):
    B = len(batch)
    max_a = max(len(x[4]) for x in batch)
    tiles = torch.from_numpy(np.stack([x[0] for x in batch]))
    gstate = torch.from_numpy(np.stack([x[1] for x in batch]))
    events = torch.from_numpy(np.stack([x[2] for x in batch])).long()
    ev_mask = torch.from_numpy(np.stack([x[3] for x in batch]))

    acts_raw = np.zeros((B, max_a, 85), dtype=np.float32)
    act_mask = np.zeros((B, max_a), dtype=bool)
    pi_t = np.zeros((B, max_a), dtype=np.float32)
    for i, x in enumerate(batch):
        na = len(x[4])
        acts_raw[i, :na] = x[4]
        act_mask[i, :na] = True
        pi_t[i, :na] = x[5]
    acts_v2, _ = derive_actions(
        torch.from_numpy(acts_raw), torch.from_numpy(act_mask),
        source_schema=FEATURE_V1, target_schema=FEATURE_V2,
    )
    return {
        'tiles': tiles,
        'global_state': gstate,
        'events': events,
        'event_mask': ev_mask,
        'actions': acts_v2,
        'action_mask': torch.from_numpy(act_mask),
        'pi_targets': torch.from_numpy(pi_t),
        'labels': torch.tensor([x[6] for x in batch], dtype=torch.long),
        'round_deltas': torch.tensor([x[7] for x in batch], dtype=torch.float32),
        'final_ranks': torch.tensor([x[8] for x in batch], dtype=torch.long),
        'awr_weights': torch.tensor([x[9] for x in batch], dtype=torch.float32),
    }


def _masked_policy_kl(target_probs: torch.Tensor, student_logits: torch.Tensor,
                      action_mask: torch.Tensor) -> torch.Tensor:
    s_clean = student_logits.masked_fill(~action_mask, -1e9)
    log_p_s = F.log_softmax(s_clean, dim=-1).masked_fill(~action_mask, 0.0)
    p_t = target_probs.masked_fill(~action_mask, 0.0)
    log_p_t = torch.log(p_t.clamp(min=1e-8)).masked_fill(~action_mask, 0.0)
    return (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()


def freeze_belief_heads(model, freeze_event_encoder: bool = False) -> int:
    """Freeze explicit belief heads so post-hoc calibration never degrades."""
    frozen = 0
    for name, par in model.named_parameters():
        if name.startswith(BELIEF_HEAD_PREFIXES) or (freeze_event_encoder and name.startswith('event_')):
            par.requires_grad_(False)
            frozen += par.numel()
    return frozen


def evaluate_policy_and_calibration(model, val_loader, device, amp_dtype) -> tuple[dict, dict, dict]:
    model.eval()
    hit = 0
    tot = 0
    pol_loss = 0.0
    with torch.inference_mode():
        for batch in val_loader:
            B = batch['tiles'].size(0)
            tiles = batch['tiles'].to(device)
            gstate = batch['global_state'].to(device)
            events = batch['events'].to(device)
            ev_mask = batch['event_mask'].to(device)
            actions = batch['actions'].to(device)
            act_mask = batch['action_mask'].to(device)
            labels = batch['labels'].to(device)
            with torch.autocast(device.type, dtype=amp_dt if (amp_dt := amp_dtype) is not None else torch.float32,
                                enabled=(device.type == 'cuda')):
                out = model(tiles, gstate, events, ev_mask, actions, act_mask)
            logits = out['policy_logits'].float()
            pol_loss += float(F.cross_entropy(logits, labels).item()) * B
            hit += int((logits.argmax(dim=-1) == labels).sum().item())
            tot += B

    cal, diag = fit_calibration_on_loader(model, val_loader, device, amp_dtype=amp_dtype)
    metrics = {
        'val_samples': tot,
        'val_policy_ce': pol_loss / max(1, tot),
        'val_top1': hit / max(1, tot),
        'tenpai_ece_after': float(diag['tenpai']['ece_after']),
        'wait_ece_after': float(diag['wait']['ece_after']),
        'tenpai_brier_after': float(diag['tenpai']['brier_after']),
        'wait_brier_after': float(diag['wait']['brier_after']),
    }
    return metrics, cal, diag


def train_exit_finetune(
    base_checkpoint: Path,
    exit_buffer_dir: Path,
    sl_data_dir: Path,
    out_dir: Path,
    *,
    epochs: int = 2,
    batch_size: int = 64,
    lr: float = 1.5e-5,
    kl_prior_weight: float = 0.35,
    awr_weight: float = 0.25,
    belief_anchor_weight: float = 2.0,
    max_anchor_games: int = 200,
    max_val_games: int | None = None,
    max_tenpai_ece: float = 0.01,
    max_wait_ece: float = 0.001,
    augment_suits: bool = True,
    resume: bool = False,
    seed: int = 20261210,
) -> dict:
    """Fine-tune System-1 & Value heads on Selective ExIt critical states with strict
    KL-prior anchoring and hard belief ECE acceptance gates.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dt = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float32

    model, base_meta = load_v7_checkpoint(base_checkpoint, map_location=device)
    ref_model, _ = load_v7_checkpoint(base_checkpoint, map_location=device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    frozen_params = freeze_belief_heads(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f'[ExItTrain] Frozen belief-head params={frozen_params:,}, trainable={sum(p.numel() for p in trainable):,}',
          flush=True)

    exit_ds = ExItBufferDataset(exit_buffer_dir)
    exit_loader = DataLoader(exit_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_exit)

    anchor_ds = V7ShardDataset(sl_data_dir, 'train', max_games=max_anchor_games)
    anchor_loader = DataLoader(anchor_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_v7)

    val_ds = V7ShardDataset(sl_data_dir, 'validation', max_games=max_val_games)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_v7)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    start_epoch = 1
    global_step = 0
    history = []
    state_path = out_dir / 'trainer_state.pt'

    if resume and state_path.is_file():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        start_epoch = int(st['next_epoch'])
        global_step = int(st['global_step'])
        history = list(st.get('history', []))

    # Baseline calibration & policy reference before fine-tuning
    base_metrics, base_cal, _ = evaluate_policy_and_calibration(model, val_loader, device, amp_dt)
    best_score = -1e9
    saved_best = False

    anchor_iter = iter(anchor_loader)
    t0 = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0

        for e_batch in exit_loader:
            try:
                a_batch = next(anchor_iter)
            except StopIteration:
                anchor_iter = iter(anchor_loader)
                a_batch = next(anchor_iter)
            if augment_suits:
                a_batch = augment_v7_batch(a_batch)

            # 1. Critical-state Selective ExIt + AWR + KL-prior loss
            e_tiles = e_batch['tiles'].to(device)
            e_gs = e_batch['global_state'].to(device)
            e_ev = e_batch['events'].to(device)
            e_em = e_batch['event_mask'].to(device)
            e_act = e_batch['actions'].to(device)
            e_am = e_batch['action_mask'].to(device)
            e_pi = e_batch['pi_targets'].to(device)
            e_lbl = e_batch['labels'].to(device)
            e_rd = e_batch['round_deltas'].to(device)
            e_rk = e_batch['final_ranks'].to(device)
            e_awr = e_batch['awr_weights'].to(device)

            # 2. Supervised + Belief-manifold anchor batch
            a_tiles = a_batch['tiles'].to(device)
            a_gs = a_batch['global_state'].to(device)
            a_ev = a_batch['events'].to(device)
            a_em = a_batch['event_mask'].to(device)
            a_act = a_batch['actions'].to(device)
            a_am = a_batch['action_mask'].to(device)
            a_lbl = a_batch['labels'].to(device)

            with torch.autocast(device.type, dtype=amp_dt, enabled=(device.type == 'cuda')):
                with torch.inference_mode():
                    ref_e = ref_model(e_tiles, e_gs, e_ev, e_em, e_act, e_am)
                    ref_a = ref_model(a_tiles, a_gs, a_ev, a_em, a_act, a_am)
                    ref_e_probs = torch.softmax(ref_e['policy_logits'].float().masked_fill(~e_am, -1e9), dim=-1)
                    ref_a_probs = torch.softmax(ref_a['policy_logits'].float().masked_fill(~a_am, -1e9), dim=-1)

                out_e = model(e_tiles, e_gs, e_ev, e_em, e_act, e_am)
                out_a = model(a_tiles, a_gs, a_ev, a_em, a_act, a_am)

                logits_e = out_e['policy_logits'].float()
                loss_distill = _masked_policy_kl(e_pi, logits_e, e_am)
                per_sample_ce = F.cross_entropy(logits_e, e_lbl, reduction='none')
                loss_awr = (e_awr * per_sample_ce).mean()
                loss_kl_e = _masked_policy_kl(ref_e_probs, logits_e, e_am)
                loss_val_e = 0.20 * F.smooth_l1_loss(out_e['delta_pred'].float(), e_rd) + \
                             0.15 * F.cross_entropy(out_e['rank_logits'].float(), e_rk)

                logits_a = out_a['policy_logits'].float()
                loss_anchor_pol = 0.5 * F.cross_entropy(logits_a, a_lbl) + \
                                  0.5 * _masked_policy_kl(ref_a_probs, logits_a, a_am)
                # Belief-logit consistency anchor keeps shared trunk strictly aligned with calibrated heads
                loss_belief_cons = (
                    F.mse_loss(out_a['tenpai_logits'].float(), ref_a['tenpai_logits'].float())
                    + F.mse_loss(out_a['wait_logits'].float(), ref_a['wait_logits'].float())
                    + 0.25 * F.mse_loss(out_a['owner_logits'].float(), ref_a['owner_logits'].float())
                )

                loss = (
                    loss_distill
                    + awr_weight * loss_awr
                    + kl_prior_weight * loss_kl_e
                    + loss_val_e
                    + 0.5 * loss_anchor_pol
                    + belief_anchor_weight * loss_belief_cons
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 0.5)
            opt.step()

            global_step += 1
            loss_sum += float(loss.item())
            n_batches += 1

        val_m, cal, diag = evaluate_policy_and_calibration(model, val_loader, device, amp_dt)
        cal_ok = (val_m['tenpai_ece_after'] < max_tenpai_ece) and (val_m['wait_ece_after'] < max_wait_ece)
        rec = {
            'epoch': epoch,
            'global_step': global_step,
            'elapsed_sec': round(time.perf_counter() - t0, 2),
            'train_loss': loss_sum / max(1, n_batches),
            'calibration_gate_passed': bool(cal_ok),
            'base_val': base_metrics,
            'val': val_m,
        }
        history.append(rec)
        print(
            f"[ExItTrain Epoch {epoch}/{epochs} {rec['elapsed_sec']:.1f}s] loss={rec['train_loss']:.4f} "
            f"val_top1={val_m['val_top1']:.4f} tenpai_ece={val_m['tenpai_ece_after']:.5f} "
            f"wait_ece={val_m['wait_ece_after']:.6f} gate={'PASS' if cal_ok else 'REJECT'}",
            flush=True,
        )

        clean_meta = {k: v for k, v in base_meta.items() if k not in ('format', 'config')}
        clean_meta['calibration'] = cal
        clean_meta['v8_exit_metrics'] = rec
        save_v7_checkpoint(model, out_dir / 'last.pt', **clean_meta)
        calibration_sidecar_path(out_dir / 'last.pt').write_text(
            json.dumps({'checkpoint': str((out_dir / 'last.pt').resolve()), 'calibration': cal, 'diagnostics': diag}, indent=2),
            encoding='utf8',
        )

        score = val_m['val_top1'] - 0.5 * val_m['tenpai_ece_after']
        if cal_ok and score >= best_score:
            best_score = score
            saved_best = True
            save_v7_checkpoint(model, out_dir / 'best.pt', **clean_meta)
            calibration_sidecar_path(out_dir / 'best.pt').write_text(
                json.dumps({'checkpoint': str((out_dir / 'best.pt').resolve()), 'calibration': cal, 'diagnostics': diag}, indent=2),
                encoding='utf8',
            )

        (out_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf8')
        torch.save({
            'model': model.state_dict(),
            'opt': opt.state_dict(),
            'next_epoch': epoch + 1,
            'global_step': global_step,
            'history': history,
        }, state_path)

    if not saved_best:
        raise RuntimeError(
            f'No fine-tuned epoch satisfied hard calibration gate '
            f'(tenpai_ece < {max_tenpai_ece}, wait_ece < {max_wait_ece})'
        )
    return {'base_val': base_metrics, 'history': history, 'best_checkpoint': str((out_dir / 'best.pt').resolve())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('collect', 'train', 'both'), required=True)
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'))
    p.add_argument('--micro-rollout', type=Path, default=Path('v8_runs/micro_rollout_5000g/best.pt'))
    p.add_argument('--data', type=Path, default=Path('v7_data'))
    p.add_argument('--buffer', type=Path, default=Path('v8_runs/exit_buffer_600m'))
    p.add_argument('--out', type=Path, default=Path('v8_runs/exit_finetuned'))
    p.add_argument('--seeds', type=int, default=32)
    p.add_argument('--seed-base', type=int, default=600_000_000)
    p.add_argument('--only-flips', action='store_true')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1.5e-5)
    p.add_argument('--max-anchor-games', type=int, default=250)
    p.add_argument('--max-val-games', type=int, default=None)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()

    if args.mode in ('collect', 'both'):
        collect_exit_critical_states(
            args.checkpoint,
            args.buffer,
            seeds=args.seeds,
            seed_base=args.seed_base,
            micro_rollout_ckpt=(args.micro_rollout if args.micro_rollout.is_file() else None),
            only_flips=args.only_flips,
            resume=args.resume,
        )
    if args.mode in ('train', 'both'):
        train_exit_finetune(
            args.checkpoint,
            args.buffer,
            args.data,
            args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_anchor_games=args.max_anchor_games,
            max_val_games=args.max_val_games,
            resume=args.resume,
        )


if __name__ == '__main__':
    main()
