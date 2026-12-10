"""Margin-Triggered Information-Set Belief Search (MIBS) for v7 Riichi Mahjong.

Core algorithmic properties:
  1. Strict Zero-Leakage: reconstructs a native 136-tile physical RiichiEnv
     strictly from redact(ev, pid) public events via build_public_physical_env
     (never accesses true opponent hands, draws, wall, or ura).
  2. Margin-Adaptive Compute Allocation: fast System-1 on high-margin states
     (zero shadow/search overhead); deep belief-state search ONLY on low-margin
     or high-threat critical states (plus 'never', 'random', 'always' modes).
  3. Common Random Numbers (CRN) & Strict Action Matching:
       - All root candidates share the EXACT same (hands, wall) particle worlds.
       - Red-5 vs normal-5 identity is strictly preserved; missing actions never
         silently fall back and are counted in action_match_failure_rate.
  4. Search v3 Mathematical Guarantees:
       - Stratified unweighted/self-consistent belief particles (ESS = K, no
         tenpai down-weighting).
       - Rao-Blackwellized immediate-Ron decomposition: exact analytical immediate
         deal-in probability & post-ron utility combined with conditional rollout
         given survival (zero risk double-counting, exact mixture CVaR).
       - Unified end-of-kyoku rank-utility scale across immediate Ron, terminal
         kyoku rollouts, and neural round-delta leaf evaluations.
       - Safe post-call planning (shanten & shape/ukeire prioritized when
         unthreatened; never overrides live System-1 after chi/pon).
       - CRN paired standard-error significance gate (ΔQ > z * SE_paired) to
         block Monte Carlo noise flips.
"""
from dataclasses import dataclass, field
import time
import numpy as np
import torch

from env_adapter import Candidate, RED_TILES, player_view, public_history
from riichienv import Phase, calculate_shanten
from v6_policy import FEATURE_V1, FEATURE_V2, derive_actions
from v7_agent import V7System1Agent
from v7_belief_sampler import (
    _waits_for_concealed,
    particle_effective_sample_size,
    sample_belief_particles,
)
from v7_features import encode_v7
from v7_shadow_env import build_public_physical_env

RON_BUCKET_MIDPOINTS = np.array([0.0, 1500.0, 3200.0, 6400.0, 10000.0, 16000.0], dtype=np.float64)
RANK_UTILITY = np.array([1.0, 0.35, -0.35, -1.0], dtype=np.float64)


@dataclass
class MIBSConfig:
    mode: str = 'mibs'               # 'never' | 'mibs' | 'random' | 'always'
    tau_margin: float = 0.35         # trigger when System-1 top-2 logit margin < tau_margin
    tau_threat: float = 0.45         # opponent tenpai prob threshold for elevated threat
    tau_margin_threat: float = 0.60  # looser margin threshold when under tenpai threat
    random_rate: float = 0.15        # trigger probability when mode == 'random'
    num_particles: int = 16          # K belief particles
    top_m: int = 4                   # number of root candidates to evaluate
    rollout_plies: int = 12          # depth limit (~3 full table turns)
    project_tenpai: bool = True      # use Belief-Guided Tenpai Projection
    prior_weight: float | None = None  # defaults to 0.04 in v3, 0.35 in v1/v2
    risk_weight: float = 1.0         # legacy additive weight in v1/v2; RB scale in v3
    cvar_lambda: float = 0.20        # downside risk sensitivity (CVaR tail weight)
    cvar_alpha: float = 0.25         # worst 25% distribution tail
    flip_z_threshold: float = 1.25   # CRN paired z*SE gate in v3 (0.0 disables)
    max_sim_steps: int | None = None # optional hard total sim_steps budget cap
    seed: int = 20261209
    search_version: str = 'v3'       # 'v3' (default) | 'v2' | 'v1'
    riichi_lock_draws: float = 2.0   # legacy v2 short-horizon exposure factor
    use_calibration: bool = True     # load validation calibration if available
    record_trace: bool = False       # populate agent.last_trace on triggered searches

    def effective_prior_weight(self) -> float:
        if self.prior_weight is not None:
            return float(self.prior_weight)
        return 0.04 if self.search_version == 'v3' else 0.35


@dataclass
class MIBSStats:
    total_decisions: int = 0
    multi_option_decisions: int = 0
    triggered: int = 0
    flips: int = 0
    noise_gated_flips: int = 0
    root_plan_failures: int = 0
    followup_plans: int = 0
    followup_discards: int = 0
    action_match_attempts: int = 0
    action_match_failures: int = 0
    sim_steps: int = 0
    leaf_evals: int = 0
    ess_sum: float = 0.0
    tenpai_mae_sum: float = 0.0
    system1_ms: float = 0.0
    search_ms: float = 0.0
    decision_latencies_ms: list[float] = field(default_factory=list)


def _is_suji(tile_type, safe):
    rank = tile_type % 9
    return ((rank < 3 or tile_type - 3 in safe)
            and (rank > 5 or tile_type + 3 in safe))


def _avail_counts_from_obs(obs):
    """Count remaining unseen copies (0..4) per tile type from public obs + own hand."""
    avail = [4] * 34
    for t in getattr(obs, 'hand', ()):
        avail[t // 4] -= 1
    for t in getattr(obs, 'dora_indicators', ()):
        avail[t // 4] -= 1
    for river in getattr(obs, 'discards', ()):
        for t in river:
            avail[t // 4] -= 1
    for melds in getattr(obs, 'melds', ()):
        for m in melds:
            tiles = m.tiles if hasattr(m, 'tiles') else m
            for t in tiles:
                avail[t // 4] -= 1
    for i in range(34):
        if avail[i] < 0:
            avail[i] = 0
    return avail


def _hand_shape_ukeire_score(tiles, avail):
    """Fast (<5 us, zero Rust FFI) local tile-acceptance & block synergy score."""
    c = [0] * 34
    red_bonus = 0.0
    for t in tiles:
        c[t // 4] += 1
        if t in RED_TILES:
            red_bonus += 0.35

    score = red_bonus
    for i in range(34):
        ci = c[i]
        if ci >= 3:
            score += 4.0
        elif ci == 2:
            score += 1.5 + 0.6 * avail[i]
        elif ci == 1 and i >= 27:
            # Isolated honor: value scales sharply with remaining live copies
            score += 0.08 * avail[i] if avail[i] >= 2 else -0.25

    for suit in (0, 9, 18):
        for r in range(9):
            idx = suit + r
            if c[idx] == 0:
                continue
            # Adjacent taatsu / sequence synergy
            if r <= 7 and c[idx + 1] > 0:
                if 1 <= r <= 6:  # ryanmen 23..78
                    score += 1.6 * (avail[idx - 1] + avail[idx + 2])
                elif r == 0:     # penchan 12
                    score += 1.1 * avail[idx + 2]
                else:            # penchan 89
                    score += 1.1 * avail[idx - 1]
            # Kanchan synergy
            if r <= 6 and c[idx + 2] > 0:
                score += 1.15 * avail[idx + 1]
            # Single-tile connectivity potential
            if 2 <= r <= 6:
                score += 0.18 * (avail[idx - 1] + avail[idx + 1])
            elif r in (1, 7):
                score += 0.10 * (avail[idx - 1] + avail[idx + 1])
            else:
                score += 0.03
    return score


def _fast_rollout_action(obs, *, defense_aware=False, shape_aware=False, suppress_ron=False):
    """Deterministic shanten + shape/ukeire rollout policy for particle continuation."""
    legal = obs.legal_actions()
    if len(legal) == 1:
        return legal[0]

    by_kind = {}
    discards = []
    for a in legal:
        d = a.to_dict()
        t = d['type']
        by_kind.setdefault(t, []).append((a, d))
        if t == 0:
            discards.append((a, d))

    # 0=DISCARD, 4=RON, 5=RIICHI, 6=TSUMO, 7=PASS
    if 6 in by_kind:
        return by_kind[6][0][0]
    if 4 in by_kind and not suppress_ron:
        return by_kind[4][0][0]
    if 5 in by_kind and not defense_aware:
        return by_kind[5][0][0]
    if not discards:
        if 7 in by_kind:
            return by_kind[7][0][0]
        return legal[0]

    hand = list(obs.hand)
    # Prefer discarding non-red copy when both red and normal 5 exist in hand
    discards_ordered = sorted(discards, key=lambda pair: (pair[1].get('tile') in RED_TILES))
    by_tile_type = {}
    for a, d in discards_ordered:
        tile = d.get('tile')
        if tile is None or tile not in hand or tile // 4 in by_tile_type:
            continue
        tt = tile // 4
        idx = hand.index(tile)
        sub = hand[:idx] + hand[idx + 1:]
        by_tile_type[tt] = (a, calculate_shanten(sub), tt < 27 and 2 <= tt % 9 <= 6, sub)

    if not by_tile_type:
        return discards[0][0]
    if defense_aware and not obs.riichi_declared[obs.player_id]:
        threats = [p for p, declared in enumerate(obs.riichi_declared)
                   if declared and p != obs.player_id]
        if threats and min(entry[1] for entry in by_tile_type.values()) >= 1:
            safe_sets = [{tile // 4 for tile in obs.discards[p]} for p in threats]

            def defense_key(item):
                tt, (_, shanten, middle, _) = item
                unsafe = [safe for safe in safe_sets if tt not in safe]
                unsuji = sum(tt >= 27 or not _is_suji(tt, safe) for safe in unsafe)
                return len(unsafe), unsuji, tt < 27, shanten, middle

            return min(by_tile_type.items(), key=defense_key)[1][0]
    if 5 in by_kind:
        return by_kind[5][0][0]
    if shape_aware:
        min_sh = min(entry[1] for entry in by_tile_type.values())
        avail = _avail_counts_from_obs(obs)
        best_act = None
        best_key = None
        for tt, (act, sh, middle, sub) in by_tile_type.items():
            if sh != min_sh:
                continue
            key = (-_hand_shape_ukeire_score(sub, avail), middle)
            if best_key is None or key < best_key:
                best_key = key
                best_act = act
        if best_act is not None:
            return best_act
    return min(by_tile_type.values(), key=lambda entry: (entry[1], entry[2]))[0]


def _tile_sig(tile):
    if tile is None:
        return None
    return (tile // 4, tile in RED_TILES)


def _consume_sig(tiles):
    return tuple(sorted((t // 4, t in RED_TILES) for t in tiles))


def _match_candidate_in_legal(target_cand, legal_actions):
    """Strictly map a root Candidate onto an equivalent legal Action in a cloned
    particle env, preserving red-5 vs normal-5 identity on both tile and
    consume_tiles. Returns None on mismatch (NEVER silently substitutes another
    action)."""
    target_phys_consume = tuple(sorted(target_cand.consume_tiles))
    # Pass 1: exact physical tile ID match
    for a in legal_actions:
        c = Candidate.from_action(a)
        if (c.kind == target_cand.kind
                and c.tile == target_cand.tile
                and tuple(sorted(c.consume_tiles)) == target_phys_consume):
            return a
    # Pass 2: exact semantic match preserving (tile_type, is_red)
    target_tsig = _tile_sig(target_cand.tile)
    target_csig = _consume_sig(target_cand.consume_tiles)
    for a in legal_actions:
        c = Candidate.from_action(a)
        if (c.kind == target_cand.kind
                and _tile_sig(c.tile) == target_tsig
                and _consume_sig(c.consume_tiles) == target_csig):
            return a
    return None


def _scores_to_rank_utility(scores, pid, remaining_rounds_frac=0.5):
    s = np.asarray(scores, dtype=np.float64)
    diff = (s[pid] - s) / (6000.0 + 10000.0 * remaining_rounds_frac)
    others = np.delete(diff, pid)
    expected_beaten = float(np.sum(1.0 / (1.0 + np.exp(-np.clip(others, -10.0, 10.0)))))
    return (expected_beaten / 1.5) - 1.0


def _weighted_cvar(utilities, weights, alpha):
    """Exact lower-tail CVaR_alpha for discrete distribution (utilities, weights)."""
    u = np.asarray(utilities, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = w > 0.0
    if not mask.any():
        return float(np.mean(u)) if len(u) else 0.0
    u = u[mask]
    w = w[mask]
    w = w / float(w.sum())
    if alpha <= 0.0:
        return float(u.min())
    if alpha >= 1.0:
        return float(np.sum(w * u))
    order = np.argsort(u, kind='mergesort')
    u_s, w_s = u[order], w[order]
    rem = float(alpha)
    acc = 0.0
    for val, wt in zip(u_s, w_s):
        take = min(rem, float(wt))
        acc += take * float(val)
        rem -= take
        if rem <= 1e-12:
            break
    return acc / float(alpha)


def _round_start_scores_from_log(mjai_log, fallback_scores):
    """Extract current kyoku's public starting scores from latest start_kyoku event."""
    if mjai_log:
        for ev in reversed(mjai_log):
            if ev.get('type') == 'start_kyoku' and 'scores' in ev:
                return np.asarray(ev['scores'], dtype=np.float64)
    return np.asarray(fallback_scores, dtype=np.float64)


class V7MIBSAgent:
    """Margin-Triggered Information-Set Belief Search agent."""
    def __init__(self, checkpoint, config=None, device=None):
        self.cfg = config or MIBSConfig()
        use_cal = bool(self.cfg.use_calibration and self.cfg.search_version == 'v3')
        self.sys1 = V7System1Agent(checkpoint, device=device, use_calibration=use_cal)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.stats = MIBSStats()
        self._pending_discard = None
        self.last_trace = None

    def reset_match(self, seat):
        self._pending_discard = None
        self.last_trace = None

    def _under_threat(self, view, info):
        return (float(np.max(info.tenpai_prob)) >= self.cfg.tau_threat
                or (self.cfg.search_version in ('v2', 'v3')
                    and any(declared for p, declared in enumerate(view.riichi_declared)
                            if p != view.player_id)))

    def _should_trigger(self, view, info):
        if len(view.candidates) <= 1:
            return False
        if self.cfg.max_sim_steps is not None and self.stats.sim_steps >= self.cfg.max_sim_steps:
            return False
        mode = self.cfg.mode
        if mode == 'never':
            return False
        if mode == 'always':
            return True
        if mode == 'random':
            return bool(self.rng.random() < self.cfg.random_rate)
        if info.margin < self.cfg.tau_margin:
            return True
        if self._under_threat(view, info) and info.margin < self.cfg.tau_margin_threat:
            return True
        return False

    def _select_root_candidates(self, view, info, tile_risk=None):
        probs = info.policy_probs
        order = list(np.argsort(-probs))
        indices = info.indices
        # Guarantee System-1's exact chosen_index sits at root_cands[0] for paired CRN comparison
        sys1_slot = next((s for s, idx in enumerate(indices) if idx == info.chosen_index), order[0])
        if sys1_slot in order:
            order.remove(sys1_slot)
        order.insert(0, sys1_slot)

        selected_slots = list(order[:self.cfg.top_m])
        if self._under_threat(view, info):
            best_safe_slot = None
            best_risk = 1e9
            if tile_risk is None:
                tile_risk = info.wait_prob.sum(axis=0)
            for slot, cand_idx in enumerate(indices):
                c = view.candidates[cand_idx]
                if c.kind == 'discard' and c.tile is not None:
                    r = float(tile_risk[c.tile // 4])
                    if r < best_risk:
                        best_risk = r
                        best_safe_slot = slot
            if best_safe_slot is not None and best_safe_slot not in selected_slots:
                selected_slots.append(best_safe_slot)
        return [(slot, indices[slot]) for slot in selected_slots]

    @torch.inference_mode()
    def _batch_leaf_values(self, leaf_views, leaf_logs, *, pid=None, round_start_scores=None, rem_frac=0.5):
        if not leaf_views:
            return np.zeros((0,), dtype=np.float64)
        encs = [encode_v7(v, full_public_events=public_history(log)) for v, log in zip(leaf_views, leaf_logs)]
        B = len(encs)
        max_a = max(len(e.actions) for e in encs)
        tiles = torch.from_numpy(np.stack([e.tiles for e in encs])).to(self.sys1.device)
        gstate = torch.from_numpy(np.stack([e.global_state for e in encs])).to(self.sys1.device)
        events = torch.from_numpy(np.stack([e.events for e in encs])).long().to(self.sys1.device)
        ev_mask = torch.from_numpy(np.stack([e.event_mask for e in encs])).to(self.sys1.device)
        acts_raw = np.zeros((B, max_a, 85), dtype=np.float32)
        act_mask = np.zeros((B, max_a), dtype=bool)
        for i, e in enumerate(encs):
            acts_raw[i, :len(e.actions)] = e.actions
            act_mask[i, :len(e.actions)] = True
        acts_v1 = torch.from_numpy(acts_raw).to(self.sys1.device)
        act_mask_t = torch.from_numpy(act_mask).to(self.sys1.device)
        acts_v2, _ = derive_actions(acts_v1, act_mask_t, source_schema=FEATURE_V1, target_schema=FEATURE_V2)

        out = self.sys1.model(tiles, gstate, events, ev_mask, acts_v2, act_mask_t)
        delta_preds = out['delta_pred'].float().cpu().numpy()

        if self.cfg.search_version == 'v3' and pid is not None and round_start_scores is not None:
            # Unified kyoku-end rank-utility scale: map predicted end-of-kyoku score
            # round_start_scores + conserved(10000 * delta_pred) through the EXACT
            # same _scores_to_rank_utility curve used for terminal kyokus & Ron!
            base_s = np.asarray(round_start_scores, dtype=np.float64)
            vals = np.empty((B,), dtype=np.float64)
            for i in range(B):
                d_pts = 10000.0 * float(np.clip(delta_preds[i], -3.6, 3.6))
                est = base_s.copy()
                est[pid] += d_pts
                for opp in range(4):
                    if opp != pid:
                        est[opp] -= d_pts / 3.0
                vals[i] = _scores_to_rank_utility(est, pid, rem_frac)
            return vals

        T_rk = self.sys1.calibration.get('T_rank', 1.0)
        rank_probs = torch.softmax(out['rank_logits'].float() / T_rk, dim=-1).cpu().numpy()
        return rank_probs @ RANK_UTILITY + 0.15 * np.tanh(delta_preds)

    def _immediate_belief_risk_penalty(self, cand, info):
        """Original v1 penalty, kept for reproducible historical audits."""
        if cand.kind not in ('discard', 'riichi') or cand.tile is None:
            return 0.0
        tt = cand.tile // 4
        cond_probs = info.ron_bucket_prob[:, 1:]
        cond_sums = cond_probs.sum(axis=1, keepdims=True)
        cond_exp = np.where(
            cond_sums[:, 0] > 1e-4,
            (cond_probs / np.maximum(cond_sums, 1e-4)) @ RON_BUCKET_MIDPOINTS[1:],
            4500.0,
        )
        expected_loss_pts = float(np.sum(info.wait_prob[:, tt] * cond_exp))
        return -expected_loss_pts / 8000.0

    def _ron_model_by_tile(self, view, info, rem_frac):
        """Compute per-tile immediate Ron probability P_ron[34], conditional post-Ron
        rank utility U_ron[34], and expected utility drop loss[34]."""
        pid = view.player_id
        scores = np.asarray(view.scores, dtype=np.float64)
        base_u = _scores_to_rank_utility(scores, pid, rem_frac)

        survive = np.ones(34, dtype=np.float64)
        weighted_u = np.zeros(34, dtype=np.float64)
        weight_sum = np.zeros(34, dtype=np.float64)
        additive_loss = np.zeros(34, dtype=np.float64)

        for rel, seat in enumerate((pid + off) % 4 for off in (1, 2, 3)):
            probs = info.ron_bucket_prob[rel, 1:]
            points = RON_BUCKET_MIDPOINTS[1:] if probs.sum() > 1e-4 else (4500.0,)
            bucket_u = []
            for amount in points:
                after = scores.copy()
                transfer = amount + 300 * view.honba
                after[pid] -= transfer
                after[seat] += transfer + 1000 * view.riichi_sticks
                bucket_u.append(_scores_to_rank_utility(after, pid, rem_frac))
            exp_u_after = float(np.average(bucket_u, weights=probs)) if len(points) > 1 else float(bucket_u[0])

            wait = np.clip(info.wait_prob[rel].copy().astype(np.float64), 0.0, 0.999)
            # Permanent furiten: a tile in an opponent's river cannot be a legal Ron for them
            wait[list({t // 4 for t in view.discards[seat]})] = 0.0

            survive *= (1.0 - wait)
            weighted_u += wait * exp_u_after
            weight_sum += wait
            additive_loss += wait * (base_u - exp_u_after)

        p_ron = 1.0 - survive
        u_ron = np.where(weight_sum > 1e-9, weighted_u / np.maximum(weight_sum, 1e-9), base_u)
        return p_ron, u_ron, additive_loss

    def _rank_loss_by_tile(self, view, info, rem_frac):
        """Expected short-term loss in rank-utility units (backward-compatible helper)."""
        _, _, additive_loss = self._ron_model_by_tile(view, info, rem_frac)
        return additive_loss

    def _opening_plan(self, base_env, view, cand, tile_loss, info=None):
        """Select and price the engine-legal opening discard after riichi or chi/pon."""
        if cand.kind == 'discard' and cand.tile is not None:
            return float(tile_loss[cand.tile // 4]), None
        if cand.kind not in ('riichi', 'chi', 'pon'):
            return 0.0, None

        pid = view.player_id
        probe = base_env.clone()
        obs = probe.get_observations()
        root = _match_candidate_in_legal(cand, obs[pid].legal_actions()) if pid in obs else None
        if root is None:
            return float('inf'), None
        actions = {pid: root}
        for seat, other in obs.items():
            if seat != pid and other.legal_actions():
                actions[seat] = _match_candidate_in_legal(Candidate('pass', None, ()), other.legal_actions())
                if actions[seat] is None:
                    return float('inf'), None
        updated = probe.step(actions).get(pid)
        if updated is None:
            return float('inf'), None

        hand = list(updated.hand)
        discards = [Candidate.from_action(a).tile for a in updated.legal_actions() if a.to_dict()['type'] == 0]
        if not discards:
            return float('inf'), None

        visible = set(view.hand) | set(view.dora_indicators)
        visible.update(t for river in view.discards for t in river)
        visible.update(t for melds in view.melds for meld in melds for t in meld)
        unseen_counts = np.maximum(0, 4 - np.bincount([t // 4 for t in visible], minlength=34))

        if self.cfg.search_version == 'v2':
            def discard_key_v2(tile):
                remaining = hand.copy()
                remaining.remove(tile)
                loss = float(tile_loss[tile // 4])
                if cand.kind == 'riichi' and unseen_counts.sum():
                    held_loss = min(tile_loss[t // 4] for t in remaining)
                    excess = np.maximum(tile_loss - held_loss, 0.0)
                    loss += self.cfg.riichi_lock_draws * float(np.average(excess, weights=unseen_counts))
                return loss, calculate_shanten(remaining), tile in RED_TILES

            tile = min(discards, key=discard_key_v2)
            return discard_key_v2(tile)[0], _tile_sig(tile)

        # --- v3 Opening Plan ---
        avail_list = [int(x) for x in unseen_counts]
        own_river_types = {t // 4 for t in view.discards[pid]}
        has_melds_after = (cand.kind in ('chi', 'pon')) or (len(view.melds[pid]) > 0)
        under_threat = (self._under_threat(view, info) if info is not None
                        else bool(float(np.max(tile_loss)) >= 0.025))

        entries = []
        for tile in discards:
            remaining = hand.copy()
            remaining.remove(tile)
            sh = calculate_shanten(remaining)
            loss = float(tile_loss[tile // 4])
            is_red = tile in RED_TILES
            if cand.kind == 'riichi' or sh == 0:
                waits = _waits_for_concealed(remaining, has_melds_after)
                furiten = any(w in own_river_types for w in waits)
                live_waits = 0 if furiten else sum(avail_list[w] for w in waits)
                shape_val = float(live_waits)
            else:
                shape_val = _hand_shape_ukeire_score(remaining, avail_list)
            entries.append((tile, sh, loss, shape_val, is_red))

        min_sh = min(e[1] for e in entries)
        if cand.kind == 'riichi':
            # All legal post-riichi discards have sh == 0; balance declaration safety vs live wait width
            best = min(entries, key=lambda e: (e[2] - 0.008 * e[3] + 0.003 * int(e[4]), int(e[4])))
        elif not under_threat:
            # Unthreatened chi/pon: strictly preserve shanten & shape/ukeire first!
            best = min(entries, key=lambda e: (e[1], -round(e[3], 3), round(e[2], 4), int(e[4])))
        else:
            # Under threat: only trade 1 shanten if shanten-optimal discards carry major deal-in danger (>0.04)
            best = min(entries, key=lambda e: (e[2] + 0.04 * (e[1] - min_sh) - 0.0015 * e[3] + 0.003 * int(e[4])))

        chosen_tile = best[0]
        return float(tile_loss[chosen_tile // 4]), _tile_sig(chosen_tile)

    def _consume_pending_discard(self, view, mjai_log):
        pending, self._pending_discard = self._pending_discard, None
        if pending is None:
            return None
        offset, pid, event_kind, tile_sig = pending
        if (len(mjai_log) != offset + 1 or view.player_id != pid
                or mjai_log[-1].get('type') != event_kind or mjai_log[-1].get('actor') != pid):
            return None
        for idx, cand in enumerate(view.candidates):
            if cand.kind == 'discard' and _tile_sig(cand.tile) == tile_sig:
                return idx
        return None

    def _build_base_env(self, mjai_log, pid):
        return build_public_physical_env(mjai_log, pid)

    def choose(self, view, mjai_log):
        t_total_start = time.perf_counter()
        self.last_trace = None
        self.stats.total_decisions += 1
        pid = view.player_id

        followup = self._consume_pending_discard(view, mjai_log)
        if followup is not None:
            self.stats.multi_option_decisions += int(len(view.candidates) > 1)
            self.stats.followup_discards += 1
            self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
            return followup

        t0 = time.perf_counter()
        info = self.sys1.evaluate_view(view, mjai_log=mjai_log)
        self.stats.system1_ms += (time.perf_counter() - t0) * 1000.0

        if len(view.candidates) <= 1:
            self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
            return info.chosen_index
        self.stats.multi_option_decisions += 1

        if not self._should_trigger(view, info):
            self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
            return info.chosen_index

        self.stats.triggered += 1
        ts = time.perf_counter()

        # Reconstruct native 136-tile physical base_env strictly from redacted public events
        base_env = self._build_base_env(mjai_log, pid)
        base_view = player_view(base_env.get_observation(pid))

        ver = self.cfg.search_version
        is_v3 = (ver == 'v3')
        is_v2 = (ver == 'v2')
        round_idx = min(7, int(view.round_wind) * 4 + (int(view.kyoku_number) - 1))
        rem_frac = max(0.05, (7 - round_idx) / 7.0)
        round_start_scores = _round_start_scores_from_log(mjai_log, view.scores)

        if is_v3 or is_v2:
            p_ron_by_tile, u_ron_by_tile, tile_loss = self._ron_model_by_tile(view, info, rem_frac)
        else:
            p_ron_by_tile, u_ron_by_tile, tile_loss = None, None, None

        root_cands = self._select_root_candidates(view, info, tile_loss)
        plans = ({idx: self._opening_plan(base_env, view, view.candidates[idx], tile_loss, info=info)
                  for _, idx in root_cands}
                 if (is_v3 or is_v2) else {})

        particles = sample_belief_particles(
            base_view,
            info.owner_prob,
            info.tenpai_prob,
            info.wait_prob,
            num_particles=self.cfg.num_particles,
            rng=self.rng,
            project_tenpai=self.cfg.project_tenpai,
            stratified_tenpai=is_v3,
            legacy_wait_reweight=(not is_v3),
        )

        # Particle diagnostics: Effective Sample Size & tenpai realization MAE
        ess = particle_effective_sample_size(particles)
        self.stats.ess_sum += ess
        rel_seats = [(pid + r) % 4 for r in range(1, 4)]
        target_tp = np.array([
            1.0 if view.riichi_declared[rel_seats[r]] else float(info.tenpai_prob[r])
            for r in range(3)
        ], dtype=np.float64)
        realized_tp = np.array([
            sum(p.weight * float(p.opp_is_tenpai[r]) for p in particles)
            for r in range(3)
        ], dtype=np.float64)
        tenpai_mae = float(np.mean(np.abs(realized_tp - target_tp)))
        self.stats.tenpai_mae_sum += tenpai_mae

        # Common Random Numbers (CRN): shuffle unseen wall ONCE per particle so
        # ALL root candidates share the EXACT same (hands, wall) particle worlds!
        # Note: In RiichiEnv, env.wall is a stack popped from the BACK (env.wall[-1]),
        # with the 14-tile dead wall at the FRONT (env.wall[:14], dora indicators at 4, 6, ...).
        # Preserve exact dead-wall dora positions so revealed dora indicators are NEVER drawn!
        base_wall = list(base_env.wall)
        base_doras = list(base_env.dora_indicators)
        dora_slot_map = {base_wall.index(d): d for d in base_doras if d in base_wall}
        particle_walls = []
        for part in particles:
            wall_live = list(part.wall_pool)
            self.rng.shuffle(wall_live)
            if is_v3 and len(wall_live) + len(dora_slot_map) == len(base_wall):
                it = iter(wall_live)
                p_wall = [dora_slot_map[idx] if idx in dora_slot_map else next(it)
                          for idx in range(len(base_wall))]
                particle_walls.append(p_wall)
            else:
                particle_walls.append(list(base_doras) + wall_live if is_v3 else wall_live + list(base_doras))

        K = len(particles)
        M = len(root_cands)
        values = np.zeros((M, K), dtype=np.float64)
        valid_mask = np.zeros((M, K), dtype=bool)
        done_mask = np.zeros((M, K), dtype=bool)
        rb_tile_type = np.full((M, K), -1, dtype=np.int32)
        pending_leaves = []

        for m_idx, (slot, cand_idx) in enumerate(root_cands):
            target_cand = view.candidates[cand_idx]
            plan_loss, followup_sig = plans.get(cand_idx, (0.0, None))
            if not np.isfinite(plan_loss):
                self.stats.root_plan_failures += 1
                continue
            for k_idx, part in enumerate(particles):
                penv = base_env.clone()
                penv.hands = [list(h) for h in part.hands]
                penv.wall = list(particle_walls[k_idx])

                obs = {pl: ob for pl, ob in penv.get_observations().items() if ob.legal_actions()}
                self.stats.action_match_attempts += 1
                if pid not in obs:
                    self.stats.action_match_failures += 1
                    continue

                matched_root = _match_candidate_in_legal(target_cand, obs[pid].legal_actions())
                if matched_root is None:
                    self.stats.action_match_failures += 1
                    continue

                root_acts = {}
                for pl, ob in obs.items():
                    if pl == pid:
                        root_acts[pl] = matched_root
                    else:
                        root_acts[pl] = _fast_rollout_action(
                            ob, defense_aware=(is_v2 or is_v3), shape_aware=is_v3, suppress_ron=False
                        )

                just_discarded_tile = (target_cand.tile // 4
                                       if (is_v3 and target_cand.kind == 'discard' and target_cand.tile is not None)
                                       else -1)
                obs = penv.step(root_acts)
                self.stats.sim_steps += 1
                valid_mask[m_idx, k_idx] = True

                suppress_next_ron = False
                if just_discarded_tile >= 0:
                    rb_tile_type[m_idx, k_idx] = just_discarded_tile
                    if not penv.done() and penv.phase == Phase.WaitResponse:
                        suppress_next_ron = True

                plies = 0
                while not penv.done() and plies < self.cfg.rollout_plies:
                    acts = {
                        pl: _fast_rollout_action(
                            ob,
                            defense_aware=(is_v2 or is_v3),
                            shape_aware=is_v3,
                            suppress_ron=suppress_next_ron,
                        )
                        for pl, ob in obs.items() if ob.legal_actions()
                    }
                    suppress_next_ron = False
                    opened_discard_tt = -1
                    if plies == 0 and followup_sig is not None and pid in acts:
                        followup_action = next(
                            (a for a in obs[pid].legal_actions()
                             if a.to_dict()['type'] == 0
                             and _tile_sig(a.to_dict()['tile']) == followup_sig),
                            None,
                        )
                        if followup_action is not None:
                            acts[pid] = followup_action
                            if is_v3:
                                opened_discard_tt = int(followup_sig[0])
                    if not acts:
                        break
                    obs = penv.step(acts)
                    self.stats.sim_steps += 1
                    if opened_discard_tt >= 0:
                        rb_tile_type[m_idx, k_idx] = opened_discard_tt
                        if not penv.done() and penv.phase == Phase.WaitResponse:
                            suppress_next_ron = True
                    plies += 1

                if penv.done():
                    done_mask[m_idx, k_idx] = True
                    values[m_idx, k_idx] = _scores_to_rank_utility(penv.scores(), pid, rem_frac)
                elif pid in obs and obs[pid].legal_actions():
                    pending_leaves.append((m_idx, k_idx, player_view(obs[pid]), list(penv.mjai_log)))
                else:
                    # Step up to 3 more plies to reach pid's next clean decision phase if still alive
                    extra = 0
                    while not penv.done() and pid not in obs and extra < 3:
                        acts = {
                            pl: _fast_rollout_action(
                                ob,
                                defense_aware=(is_v2 or is_v3),
                                shape_aware=is_v3,
                                suppress_ron=suppress_next_ron,
                            )
                            for pl, ob in obs.items() if ob.legal_actions()
                        }
                        suppress_next_ron = False
                        if not acts:
                            break
                        obs = penv.step(acts)
                        self.stats.sim_steps += 1
                        extra += 1
                    if not penv.done() and pid in obs and obs[pid].legal_actions():
                        pending_leaves.append((m_idx, k_idx, player_view(obs[pid]), list(penv.mjai_log)))
                    else:
                        done_mask[m_idx, k_idx] = penv.done()
                        values[m_idx, k_idx] = _scores_to_rank_utility(penv.scores(), pid, rem_frac)

        if pending_leaves:
            self.stats.leaf_evals += len(pending_leaves)
            leaf_vals = self._batch_leaf_values(
                [x[2] for x in pending_leaves],
                [x[3] for x in pending_leaves],
                pid=pid,
                round_start_scores=round_start_scores,
                rem_frac=rem_frac,
            )
            for (m_idx, k_idx, _, _), val in zip(pending_leaves, leaf_vals):
                values[m_idx, k_idx] = float(val)

        raw_weights = np.array([p.weight for p in particles], dtype=np.float64)
        prior_w = self.cfg.effective_prior_weight()

        # Per-particle Rao-Blackwellized expected utility matrix for CRN paired SE
        rb_values = values.copy()
        if is_v3:
            for m_idx in range(M):
                for k_idx in range(K):
                    tt = int(rb_tile_type[m_idx, k_idx])
                    if valid_mask[m_idx, k_idx] and tt >= 0:
                        pr = float(p_ron_by_tile[tt])
                        ur = float(u_ron_by_tile[tt])
                        rb_values[m_idx, k_idx] = pr * ur + (1.0 - pr) * values[m_idx, k_idx]

        cand_evals = []
        for m_idx, (slot, cand_idx) in enumerate(root_cands):
            vm = valid_mask[m_idx]
            if not vm.any():
                continue
            w_row = raw_weights[vm]
            w_sum = float(w_row.sum())
            w_row = w_row / w_sum if w_sum > 0 else np.full(int(vm.sum()), 1.0 / int(vm.sum()))

            if is_v3:
                y_row = rb_values[m_idx, vm]
                mean_v = float(np.sum(w_row * y_row))
                # Build exact Rao-Blackwell discrete mixture distribution for CVaR
                mix_u = []
                mix_w = []
                for wk, vk, tt in zip(w_row, values[m_idx, vm], rb_tile_type[m_idx, vm]):
                    if tt >= 0:
                        pr = float(p_ron_by_tile[int(tt)])
                        ur = float(u_ron_by_tile[int(tt)])
                        if pr > 0.0:
                            mix_u.append(ur)
                            mix_w.append(float(wk) * pr)
                        if pr < 1.0:
                            mix_u.append(float(vk))
                            mix_w.append(float(wk) * (1.0 - pr))
                    else:
                        mix_u.append(float(vk))
                        mix_w.append(float(wk))
                cvar_v = _weighted_cvar(mix_u, mix_w, self.cfg.cvar_alpha)
                risk_pen = 0.0
                log_prior = float(np.log(max(float(info.policy_probs[slot]), 1e-6)))
                total_q = (
                    (1.0 - self.cfg.cvar_lambda) * mean_v
                    + self.cfg.cvar_lambda * cvar_v
                    + prior_w * log_prior
                )
            else:
                v_row = values[m_idx, vm]
                mean_v = float(np.sum(w_row * v_row))
                tail_k = max(1, int(np.ceil(self.cfg.cvar_alpha * len(v_row))))
                cvar_v = float(np.mean(np.sort(v_row)[:tail_k]))
                risk_pen = (-plans[cand_idx][0] if is_v2
                            else self._immediate_belief_risk_penalty(view.candidates[cand_idx], info))
                log_prior = float(np.log(max(float(info.policy_probs[slot]), 1e-6)))
                total_q = (
                    (1.0 - self.cfg.cvar_lambda) * mean_v
                    + self.cfg.cvar_lambda * cvar_v
                    + self.cfg.risk_weight * risk_pen
                    + prior_w * log_prior
                )

            cand_evals.append({
                'm_idx': m_idx,
                'slot': int(slot),
                'cand_idx': int(cand_idx),
                'prior_prob': float(info.policy_probs[slot]),
                'mean_v': mean_v,
                'cvar_v': cvar_v,
                'risk_pen': float(risk_pen),
                'log_prior_term': float(prior_w * log_prior),
                'total_q': float(total_q),
                'done_frac': float(done_mask[m_idx, vm].mean()),
            })

        if not cand_evals:
            best_cand_idx = info.chosen_index
            gated_out = False
        else:
            sys1_eval = next((e for e in cand_evals if e['cand_idx'] == info.chosen_index), cand_evals[0])
            sys1_m = sys1_eval['m_idx']
            best_eval = max(cand_evals, key=lambda e: e['total_q'])
            best_cand_idx = best_eval['cand_idx']
            gated_out = False

            # Compute CRN paired standard error for every challenger against System-1
            for ev in cand_evals:
                if ev['cand_idx'] == sys1_eval['cand_idx']:
                    ev['delta_q'] = 0.0
                    ev['paired_se'] = 0.0
                    ev['z_score'] = 0.0
                    continue
                dq = ev['total_q'] - sys1_eval['total_q']
                common = valid_mask[ev['m_idx']] & valid_mask[sys1_m]
                n_common = int(common.sum())
                if n_common >= 2:
                    wc = raw_weights[common]
                    wc = wc / float(wc.sum()) if wc.sum() > 0 else np.full(n_common, 1.0 / n_common)
                    diffs = rb_values[ev['m_idx'], common] - rb_values[sys1_m, common]
                    d_mean = float(np.sum(wc * diffs))
                    var_d = float(np.sum(wc * (diffs - d_mean) ** 2))
                    n_eff = 1.0 / max(float(np.sum(wc * wc)), 1e-12)
                    # Unbiased finite-sample correction n_eff / max(n_eff - 1, 1)
                    se = float(np.sqrt(var_d / max(n_eff - 1.0, 1.0)))
                else:
                    se = float('inf')
                ev['delta_q'] = float(dq)
                ev['paired_se'] = float(se)
                ev['z_score'] = float(dq / max(se, 1e-9)) if np.isfinite(se) else 0.0

            if is_v3 and best_cand_idx != sys1_eval['cand_idx'] and self.cfg.flip_z_threshold > 0.0:
                # Among candidates beating System-1, pick highest total_q that ALSO clears z * SE
                passing = [
                    ev for ev in cand_evals
                    if ev['cand_idx'] != sys1_eval['cand_idx']
                    and ev['delta_q'] > 0.0
                    and ev['delta_q'] > self.cfg.flip_z_threshold * ev['paired_se']
                ]
                if passing:
                    best_eval = max(passing, key=lambda e: e['total_q'])
                    best_cand_idx = best_eval['cand_idx']
                else:
                    self.stats.noise_gated_flips += 1
                    best_cand_idx = sys1_eval['cand_idx']
                    gated_out = True

            # Follow-up discard arming:
            #   - v2 armed _pending_discard on riichi/chi/pon (even without a flip),
            #     which bypassed System-1 after chi/pon.
            #   - v3 NEVER bypasses System-1 after chi/pon; only arms declaration
            #     discard when MIBS explicitly flips INTO riichi.
            _, followup_sig = plans.get(best_cand_idx, (0.0, None))
            if followup_sig is not None:
                kind = view.candidates[best_cand_idx].kind
                should_arm = (is_v2 or (is_v3 and kind == 'riichi' and best_cand_idx != info.chosen_index))
                if should_arm:
                    self._pending_discard = (len(mjai_log), pid, 'reach' if kind == 'riichi' else kind, followup_sig)
                    self.stats.followup_plans += 1

        if best_cand_idx != info.chosen_index:
            self.stats.flips += 1
        if self.cfg.record_trace:
            self.last_trace = {
                'margin': float(info.margin),
                'under_threat': bool(self._under_threat(view, info)),
                'max_tenpai_prob': float(np.max(info.tenpai_prob)),
                'tenpai_probs': [float(x) for x in info.tenpai_prob],
                'ess': float(ess),
                'tenpai_mae': float(tenpai_mae),
                'sys1_idx': int(info.chosen_index),
                'chosen_idx': int(best_cand_idx),
                'flipped': bool(best_cand_idx != info.chosen_index),
                'gated_out': bool(gated_out),
                'candidates': cand_evals,
            }
        self.stats.search_ms += (time.perf_counter() - ts) * 1000.0
        self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
        return best_cand_idx
