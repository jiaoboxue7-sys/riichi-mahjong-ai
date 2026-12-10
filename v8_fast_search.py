"""v8 Fast Zero-Leakage Search Operators & Drop-In Accelerated MIBS v3 Engine.

Key systems accelerations over ``v7_mibs.py`` (preserving 100% mathematical parity):
  1. Zero-dict C/Rust attribute rollout policy (``fast_rollout_action_v8``): accesses
     ``Action.action_type / tile / consume_tiles`` directly without allocating Python
     dicts via ``to_dict()`` hundreds of thousands of times per match, and evaluates
     tile-shape / ukeire in-place on a reusable 34-bin count buffer.
  2. Incremental ``obs.new_events()`` leaf event accumulation + direct observation
     leaf encoder (``encode_leaf_direct_v8``): eliminates ``list(penv.mjai_log)``
     full-round JSON conversion, ``player_view`` candidate construction, 85-d action
     feature deduplication, and ``derive_actions`` at search leaves, computing the
     exact 12-bit ``present`` vector directly from ``Action.action_type``.
  3. Value-only FP16 CUDA-graphed batched leaf evaluation via ``V8FastDualStreamRunner``.
"""
from __future__ import annotations

import json
import time
import numpy as np

from env_adapter import ACTION_NAMES, Candidate, RED_TILES, player_view
from riichienv import Phase, calculate_shanten
from v7_belief_sampler import (
    _waits_for_concealed,
    particle_effective_sample_size,
    sample_belief_particles,
)
from v7_features import (
    EVENT_DIM,
    EVENT_KIND_MAP,
    GLOBAL_SIZE,
    MAX_EVENTS,
    TILE_CHANNELS,
    parse_public_pai,
    relativize_events,
)
from v7_mibs import (
    MIBSConfig,
    MIBSStats,
    RANK_UTILITY,
    RON_BUCKET_MIDPOINTS,
    _avail_counts_from_obs,
    _is_suji,
    _round_start_scores_from_log,
    _scores_to_rank_utility,
    _tile_sig,
    _consume_sig,
    _weighted_cvar,
)
from v7_shadow_env import build_public_physical_env
from v8_fast_inference import V8FastSystem1Agent, _ALLOWED_PUBLIC_EVENTS

_KIND_TO_INT = {name: code for code, name in ACTION_NAMES.items()}
_RED_BONUS_LUT = (0.0, 0.35, 0.35 + 0.35, 0.35 + 0.35 + 0.35)


def score_counts_34(c: list[int], red_count: int, avail: list[int]) -> float:
    """Bit-identical in-place equivalent of ``v7_mibs._hand_shape_ukeire_score``."""
    score = _RED_BONUS_LUT[red_count] if red_count <= 3 else 0.35 * red_count
    for i in range(34):
        ci = c[i]
        if ci == 0:
            continue
        if ci >= 3:
            score += 4.0
        elif ci == 2:
            score += 1.5 + 0.6 * avail[i]
        elif i >= 27:
            ai = avail[i]
            score += 0.08 * ai if ai >= 2 else -0.25

    for suit in (0, 9, 18):
        for r in range(9):
            idx = suit + r
            if c[idx] == 0:
                continue
            if r <= 7 and c[idx + 1] > 0:
                if 1 <= r <= 6:
                    score += 1.6 * (avail[idx - 1] + avail[idx + 2])
                elif r == 0:
                    score += 1.1 * avail[idx + 2]
                else:
                    score += 1.1 * avail[idx - 1]
            if r <= 6 and c[idx + 2] > 0:
                score += 1.15 * avail[idx + 1]
            if 2 <= r <= 6:
                score += 0.18 * (avail[idx - 1] + avail[idx + 1])
            elif r == 1 or r == 7:
                score += 0.10 * (avail[idx - 1] + avail[idx + 1])
            else:
                score += 0.03
    return score


def fast_rollout_action_v8(obs, *, defense_aware: bool = False, shape_aware: bool = False,
                           suppress_ron: bool = False):
    """Zero-``to_dict()`` C-attribute rollout policy strictly equivalent to ``_fast_rollout_action``."""
    legal = obs.legal_actions()
    n_legal = len(legal)
    if n_legal == 1:
        return legal[0]

    tsumo_act = None
    ron_act = None
    riichi_act = None
    pass_act = None
    non_red_discards = []
    red_discards = []

    for a in legal:
        t = int(a.action_type)
        if t == 0:
            tl = a.tile
            if tl == 16 or tl == 52 or tl == 88:
                red_discards.append((a, tl))
            else:
                non_red_discards.append((a, tl))
        elif t == 6:
            if tsumo_act is None:
                tsumo_act = a
        elif t == 4:
            if ron_act is None:
                ron_act = a
        elif t == 5:
            if riichi_act is None:
                riichi_act = a
        elif t == 7:
            if pass_act is None:
                pass_act = a

    if tsumo_act is not None:
        return tsumo_act
    if ron_act is not None and not suppress_ron:
        return ron_act
    if riichi_act is not None and not defense_aware:
        return riichi_act
    if not non_red_discards and not red_discards:
        if pass_act is not None:
            return pass_act
        return legal[0]

    hand = list(obs.hand)
    first_pos: dict[int, int] = {}
    c_full = [0] * 34
    red_full = 0
    for idx, t in enumerate(hand):
        if t not in first_pos:
            first_pos[t] = idx
        c_full[t // 4] += 1
        if t == 16 or t == 52 or t == 88:
            red_full += 1

    discards_ordered = non_red_discards + red_discards if red_discards else non_red_discards
    by_tile_type: dict[int, tuple] = {}
    min_sh = 99
    for a, tile in discards_ordered:
        tt = tile // 4
        if tt in by_tile_type:
            continue
        idx = first_pos.get(tile)
        if idx is None:
            continue
        sub = hand[:idx] + hand[idx + 1:]
        sh = calculate_shanten(sub)
        if sh < min_sh:
            min_sh = sh
        middle = (tt < 27 and 2 <= tt % 9 <= 6)
        by_tile_type[tt] = (a, sh, middle, tile == 16 or tile == 52 or tile == 88)

    if not by_tile_type:
        return discards_ordered[0][0]

    if defense_aware:
        riichi_decl = obs.riichi_declared
        pid = obs.player_id
        if not riichi_decl[pid]:
            threats = [p for p in range(4) if p != pid and riichi_decl[p]]
            if threats and min_sh >= 1:
                discards_all = obs.discards
                safe_sets = [{tile // 4 for tile in discards_all[p]} for p in threats]

                best_def_act = None
                best_def_key = None
                for tt, (act, shanten, middle, _) in by_tile_type.items():
                    unsafe = [safe for safe in safe_sets if tt not in safe]
                    unsuji = sum(tt >= 27 or not _is_suji(tt, safe) for safe in unsafe)
                    key = (len(unsafe), unsuji, tt < 27, shanten, middle)
                    if best_def_key is None or key < best_def_key:
                        best_def_key = key
                        best_def_act = act
                return best_def_act

    if riichi_act is not None:
        return riichi_act

    if shape_aware:
        avail = _avail_counts_from_obs(obs)
        best_act = None
        best_key = None
        for tt, (act, sh, middle, is_red) in by_tile_type.items():
            if sh != min_sh:
                continue
            c_full[tt] -= 1
            sc = score_counts_34(c_full, red_full - (1 if is_red else 0), avail)
            c_full[tt] += 1
            key = (-sc, middle)
            if best_key is None or key < best_key:
                best_key = key
                best_act = act
        if best_act is not None:
            return best_act

    best_act = None
    best_key = None
    for act, sh, middle, _ in by_tile_type.values():
        key = (sh, middle)
        if best_key is None or key < best_key:
            best_key = key
            best_act = act
    return best_act


def match_candidate_in_legal_v8(target_cand: Candidate, legal_actions):
    """Zero-``to_dict()`` exact candidate matcher preserving red-5 vs normal-5 identity."""
    want_code = _KIND_TO_INT.get(target_cand.kind, -1)
    if want_code < 0:
        return None
    want_tile = target_cand.tile
    want_consume = target_cand.consume_tiles
    n_cons = len(want_consume)
    target_phys_consume = tuple(sorted(want_consume)) if n_cons > 1 else want_consume

    matching_kind = []
    for a in legal_actions:
        if int(a.action_type) != want_code:
            continue
        a_cons = tuple(a.consume_tiles)
        if len(a_cons) != n_cons:
            continue
        a_tile = a.tile
        a_norm_tile = a_tile if (a_tile is not None and 0 <= a_tile < 136 and want_code not in (4, 5, 6, 7, 8, 10)) else None
        a_sorted = tuple(sorted(a_cons)) if n_cons > 1 else a_cons
        if a_norm_tile == want_tile and a_sorted == target_phys_consume:
            return a
        matching_kind.append((a, a_norm_tile, a_cons))

    if not matching_kind:
        return None

    target_tsig = _tile_sig(want_tile)
    target_csig = _consume_sig(want_consume)
    for a, a_norm_tile, a_cons in matching_kind:
        if _tile_sig(a_norm_tile) == target_tsig and _consume_sig(a_cons) == target_csig:
            return a
    return None


def _defense_channels_from_obs(pid: int, riichi_declared, discards, abs_events: np.ndarray,
                               out_extra: np.ndarray):
    """Write 3 public defense channels into ``out_extra`` (shape (34, 3), pre-zeroed)."""
    riichi_opps = [p for p in range(4) if p != pid and riichi_declared[p]]
    riichi_pending0 = False
    riichi_pending1 = False
    riichi_pending2 = False
    riichi_pending3 = False
    riichi_started = [False, False, False, False]
    safe_sets = [{t // 4 for t in discards[p]} for p in range(4)]
    pending = [riichi_pending0, riichi_pending1, riichi_pending2, riichi_pending3]

    for i in range(len(abs_events)):
        kind_id = int(abs_events[i, 0])
        actor = int(abs_events[i, 1])
        if kind_id == 3 and 0 <= actor < 4:
            pending[actor] = True
        elif kind_id == 2 and 0 <= actor < 4:
            tt = int(abs_events[i, 2])
            if 0 <= tt < 34:
                if pending[actor]:
                    pending[actor] = False
                    riichi_started[actor] = True
                    if actor != pid:
                        out_extra[tt, 2] = 1.0
                if riichi_started[0]:
                    safe_sets[0].add(tt)
                if riichi_started[1]:
                    safe_sets[1].add(tt)
                if riichi_started[2]:
                    safe_sets[2].add(tt)
                if riichi_started[3]:
                    safe_sets[3].add(tt)

    if not riichi_opps:
        return

    common_safe = set.intersection(*(safe_sets[p] for p in riichi_opps))
    for tt in common_safe:
        out_extra[tt, 0] = 1.0

    inv_n = 1.0 / len(riichi_opps)
    for p in riichi_opps:
        s = safe_sets[p]
        for suit in range(3):
            base = suit * 9
            for rank in range(9):
                tt = base + rank
                if rank <= 2:
                    is_suji = (base + rank + 3) in s
                elif rank >= 6:
                    is_suji = (base + rank - 3) in s
                else:
                    is_suji = ((base + rank - 3) in s) and ((base + rank + 3) in s)
                if is_suji:
                    out_extra[tt, 1] += inv_n


def extend_abs_events_with_json(base_abs: np.ndarray, base_discard_count: int,
                                raw_json_events: list[str]) -> np.ndarray:
    """Append rollout JSON event strings onto ``base_abs`` without re-scanning the round prefix."""
    if not raw_json_events:
        return base_abs
    extra_rows = []
    dc = int(base_discard_count)
    for s in raw_json_events:
        e = json.loads(s)
        kind = e.get('type')
        if kind not in _ALLOWED_PUBLIC_EVENTS:
            continue
        kind_id = EVENT_KIND_MAP.get(kind)
        if kind_id is None:
            continue
        pai = (e.get('dora_marker') if kind in ('start_kyoku', 'dora')
               else (e.get('pai') if kind not in ('tsumo', 'reach', 'reach_accepted') else None))
        tt, is_red = parse_public_pai(pai)
        actor = e.get('actor', -1)
        target = e.get('target', -1)
        abs_actor = int(actor) if actor is not None and 0 <= int(actor) < 4 else 4
        abs_target = int(target) if target is not None and 0 <= int(target) < 4 else 4
        extra_rows.append((
            kind_id,
            abs_actor,
            tt,
            is_red,
            int(bool(e.get('tsumogiri', False))) if kind_id == 2 else 0,
            abs_target,
            min(31, dc // 3),
        ))
        if kind_id == 2:
            dc += 1
    if not extra_rows:
        return base_abs
    arr = np.asarray(extra_rows, dtype=np.uint8)
    if len(base_abs) == 0:
        return arr
    return np.concatenate((base_abs, arr), axis=0)


def encode_leaf_direct_v8(
    obs_pid,
    abs_events: np.ndarray,
    tiles_out: np.ndarray,
    gstate_out: np.ndarray,
    events_out: np.ndarray,
    ev_mask_out: np.ndarray,
    present_out: np.ndarray,
):
    """Directly encode ``obs_pid`` into pre-allocated batch slice buffers (zero ``player_view``,
    zero ``Candidate``/85-d action matrix construction, exact numerical parity with ``encode_v7``).
    """
    pid = int(obs_pid.player_id)
    hand = list(obs_pid.hand)
    drawn = obs_pid.drawn_tile
    drawn_in_hand = drawn if (drawn is not None and drawn in hand) else None
    doras = list(obs_pid.dora_indicators)
    discards = [list(d) for d in obs_pid.discards]
    melds_raw = obs_pid.melds
    melds = [[list(m.tiles) for m in ms] for ms in melds_raw]
    meld_opened = [[bool(m.opened) for m in ms] for ms in melds_raw]
    scores = obs_pid.scores
    riichi_decl = obs_pid.riichi_declared
    oya = int(obs_pid.oya)
    round_wind = int(obs_pid.round_wind)
    honba = int(obs_pid.honba)
    riichi_sticks = int(obs_pid.riichi_sticks)
    kyoku_number = int(obs_pid.kyoku_index) + 1

    # 1. Present[12] directly from C Action.action_type
    for a in obs_pid.legal_actions():
        present_out[int(a.action_type)] = 1.0

    # 2. Tile planes 0..19 + visible count plane 20 + global_state 0..45
    vis_counts = [0] * 34
    seen_phys = set()
    for t in hand:
        tt = t // 4
        tiles_out[tt, 0] += 0.25
        if t == 16 or t == 52 or t == 88:
            tiles_out[tt, 1] += 1.0
        if t not in seen_phys:
            seen_phys.add(t)
            vis_counts[tt] += 1
    if drawn_in_hand is not None:
        tiles_out[drawn_in_hand // 4, 2] = 1.0
    for t in doras:
        tt = t // 4
        tiles_out[tt, 3] += 0.25
        if t not in seen_phys:
            seen_phys.add(t)
            vis_counts[tt] += 1

    opened_cnt = [0, 0, 0, 0]
    closed_quads = [0, 0, 0, 0]
    quads = 0
    max_river_len = 0
    total_river_len = 0

    for rel in range(4):
        seat = (pid + rel) & 3
        river = discards[seat]
        rlen = len(river)
        total_river_len += rlen
        if rlen > max_river_len:
            max_river_len = rlen
        if rlen > 0:
            inv_rlen = 1.0 / rlen
            for pos, t in enumerate(river):
                tt = t // 4
                tiles_out[tt, 4 + rel] += 0.25
                tiles_out[tt, 16 + rel] = (pos + 1) * inv_rlen
                if t not in seen_phys:
                    seen_phys.add(t)
                    vis_counts[tt] += 1
            tiles_out[river[-1] // 4, 12 + rel] = 1.0

        ms = melds[seat]
        fl = meld_opened[seat]
        op_s = 0
        cq_s = 0
        for meld, is_open in zip(ms, fl):
            if is_open:
                op_s += 1
            else:
                cq_s += 1
            if len(meld) == 4:
                quads += 1
            for t in meld:
                tt = t // 4
                tiles_out[tt, 8 + rel] += 0.25
                if t not in seen_phys:
                    seen_phys.add(t)
                    vis_counts[tt] += 1
        opened_cnt[seat] = op_s
        closed_quads[seat] = cq_s

        gstate_out[rel] = scores[seat] / 50000.0
        gstate_out[4 + rel] = 1.0 if riichi_decl[seat] else 0.0
        gstate_out[8 + rel] = 1.0 if seat == oya else 0.0
        gstate_out[25 + rel] = rlen / 24.0

    for tt in range(34):
        tiles_out[tt, 20] = vis_counts[tt] * 0.25

    gstate_out[12 + min(3, round_wind)] = 1.0
    gstate_out[16 + ((pid - oya) & 3)] = 1.0
    gstate_out[20] = honba / 10.0
    gstate_out[21] = riichi_sticks / 10.0
    gstate_out[22] = len(hand) / 14.0
    gstate_out[23] = len(melds[pid]) / 4.0
    gstate_out[24] = max_river_len / 24.0
    gstate_out[29] = 1.0 if drawn_in_hand is not None else 0.0
    gstate_out[30] = total_river_len / 80.0
    gstate_out[31] = 1.0

    # global_extra (indices 32..45)
    own_extra = len(hand) - (13 - 3 * len(melds[pid]))
    draws = total_river_len + quads - sum(opened_cnt) + own_extra
    live = 70 - draws
    gstate_out[32 + (kyoku_number - 1)] = 1.0
    gstate_out[36] = live / 70.0
    gstate_out[37] = 1.0 if opened_cnt[pid] == 0 else 0.0
    for rel in range(4):
        seat = (pid + rel) & 3
        gstate_out[38 + rel] = opened_cnt[seat] * 0.25
        gstate_out[42 + rel] = closed_quads[seat] * 0.25

    # 3. Relative event stream & defense spatial channels (planes 21..23)
    rel_ev, ev_m = relativize_events(abs_events, pid, MAX_EVENTS)
    events_out[:] = rel_ev
    ev_mask_out[:] = ev_m
    _defense_channels_from_obs(pid, riichi_decl, discards, abs_events, tiles_out[:, 21:24])


def evaluate_particle_batch_v8(
    *,
    base_env,
    view,
    info,
    root_cands: list[tuple[int, int]],
    plans: dict[int, tuple[float, tuple | None]],
    particles: list,
    particle_walls: list[list[int]],
    root_abs_events: np.ndarray,
    root_discard_count: int,
    runner,
    calibration: dict,
    cfg: MIBSConfig,
    stats: MIBSStats,
    round_start_scores: np.ndarray,
    rem_frac: float,
    rollout_controller=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate ``M`` root candidates across ``K_batch`` shared CRN particles and run one
    batched value-only GPU leaf forward.

    Optional ``rollout_controller`` hook enables Phase-3 lockstep neural Micro-Rollout
    on the first ``k`` plies while reusing the exact same CRN particle worlds, Rao-Blackwell
    immediate-Ron suppression, and leaf value pipeline.

    Returns ``(values, valid_mask, done_mask, rb_tile_type)`` each of shape ``(M, K_batch)``.
    """
    pid = view.player_id
    ver = cfg.search_version
    is_v3 = (ver == 'v3')
    is_v2 = (ver == 'v2')
    K = len(particles)
    M = len(root_cands)

    values = np.zeros((M, K), dtype=np.float64)
    valid_mask = np.zeros((M, K), dtype=bool)
    done_mask = np.zeros((M, K), dtype=bool)
    rb_tile_type = np.full((M, K), -1, dtype=np.int32)

    if rollout_controller is not None:
        leaf_records = rollout_controller.run_lockstep(
            base_env=base_env,
            view=view,
            root_cands=root_cands,
            plans=plans,
            particles=particles,
            particle_walls=particle_walls,
            cfg=cfg,
            stats=stats,
            rem_frac=rem_frac,
            values=values,
            valid_mask=valid_mask,
            done_mask=done_mask,
            rb_tile_type=rb_tile_type,
        )
    else:
        leaf_records = []
        for m_idx, (_slot, cand_idx) in enumerate(root_cands):
            target_cand = view.candidates[cand_idx]
            plan_loss, followup_sig = plans.get(cand_idx, (0.0, None))
            if not np.isfinite(plan_loss):
                stats.root_plan_failures += 1
                continue

            just_discarded_tile = (
                target_cand.tile // 4
                if (is_v3 and target_cand.kind == 'discard' and target_cand.tile is not None)
                else -1
            )

            for k_idx, part in enumerate(particles):
                penv = base_env.clone()
                penv.hands = [list(h) for h in part.hands]
                penv.wall = list(particle_walls[k_idx])

                raw_obs = penv.get_observations()
                obs = {pl: ob for pl, ob in raw_obs.items() if ob.legal_actions()}
                stats.action_match_attempts += 1
                if pid not in obs:
                    stats.action_match_failures += 1
                    continue

                # Drain pid's pre-branch observation event cursor so new_events()
                # strictly yields rollout delta events after root.
                _ = obs[pid].new_events()

                matched_root = match_candidate_in_legal_v8(target_cand, obs[pid].legal_actions())
                if matched_root is None:
                    stats.action_match_failures += 1
                    continue

                root_acts = {}
                for pl, ob in obs.items():
                    if pl == pid:
                        root_acts[pl] = matched_root
                    else:
                        root_acts[pl] = fast_rollout_action_v8(
                            ob, defense_aware=(is_v2 or is_v3), shape_aware=is_v3, suppress_ron=False
                        )

                acc_json: list[str] = []
                obs = penv.step(root_acts)
                if pid in obs:
                    acc_json.extend(obs[pid].new_events())
                stats.sim_steps += 1
                valid_mask[m_idx, k_idx] = True

                suppress_next_ron = False
                if just_discarded_tile >= 0:
                    rb_tile_type[m_idx, k_idx] = just_discarded_tile
                    if not penv.done() and penv.phase == Phase.WaitResponse:
                        suppress_next_ron = True

                plies = 0
                while not penv.done() and plies < cfg.rollout_plies:
                    acts = {
                        pl: fast_rollout_action_v8(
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
                        followup_action = None
                        for a in obs[pid].legal_actions():
                            if int(a.action_type) == 0 and _tile_sig(a.tile) == followup_sig:
                                followup_action = a
                                break
                        if followup_action is not None:
                            acts[pid] = followup_action
                            if is_v3:
                                opened_discard_tt = int(followup_sig[0])
                    if not acts:
                        break
                    obs = penv.step(acts)
                    if pid in obs:
                        acc_json.extend(obs[pid].new_events())
                    stats.sim_steps += 1
                    if opened_discard_tt >= 0:
                        rb_tile_type[m_idx, k_idx] = opened_discard_tt
                        if not penv.done() and penv.phase == Phase.WaitResponse:
                            suppress_next_ron = True
                    plies += 1

                if penv.done():
                    done_mask[m_idx, k_idx] = True
                    values[m_idx, k_idx] = _scores_to_rank_utility(penv.scores(), pid, rem_frac)
                elif pid in obs and obs[pid].legal_actions():
                    leaf_records.append((m_idx, k_idx, obs[pid], acc_json))
                else:
                    extra = 0
                    while not penv.done() and pid not in obs and extra < 3:
                        acts = {
                            pl: fast_rollout_action_v8(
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
                        if pid in obs:
                            acc_json.extend(obs[pid].new_events())
                        stats.sim_steps += 1
                        extra += 1
                    if not penv.done() and pid in obs and obs[pid].legal_actions():
                        leaf_records.append((m_idx, k_idx, obs[pid], acc_json))
                    else:
                        done_mask[m_idx, k_idx] = penv.done()
                        values[m_idx, k_idx] = _scores_to_rank_utility(penv.scores(), pid, rem_frac)

    B = len(leaf_records)
    if B > 0:
        stats.leaf_evals += B
        tiles_b = np.zeros((B, 34, TILE_CHANNELS), dtype=np.float32)
        gstate_b = np.zeros((B, GLOBAL_SIZE), dtype=np.float32)
        events_b = np.zeros((B, MAX_EVENTS, EVENT_DIM), dtype=np.uint8)
        ev_mask_b = np.zeros((B, MAX_EVENTS), dtype=bool)
        present_b = np.zeros((B, 12), dtype=np.float32)

        for i, (_m, _k, obs_leaf, acc_json) in enumerate(leaf_records):
            leaf_abs = extend_abs_events_with_json(root_abs_events, root_discard_count, acc_json)
            encode_leaf_direct_v8(
                obs_leaf, leaf_abs,
                tiles_b[i], gstate_b[i], events_b[i], ev_mask_b[i], present_b[i],
            )

        delta_preds, rank_logits = runner.infer_leaf_values(
            tiles_b, gstate_b, events_b, ev_mask_b, present_b,
            need_rank_logits=(not is_v3),
        )

        if is_v3:
            base_s = np.asarray(round_start_scores, dtype=np.float64)
            for i, (m_idx, k_idx, _, _) in enumerate(leaf_records):
                d_pts = 10000.0 * float(np.clip(delta_preds[i], -3.6, 3.6))
                est = base_s.copy()
                est[pid] += d_pts
                for opp in range(4):
                    if opp != pid:
                        est[opp] -= d_pts / 3.0
                values[m_idx, k_idx] = _scores_to_rank_utility(est, pid, rem_frac)
        else:
            T_rk = float(calibration.get('T_rank', 1.0))
            scaled = rank_logits.astype(np.float64) / T_rk
            scaled -= scaled.max(axis=-1, keepdims=True)
            exp_r = np.exp(scaled)
            rk_probs = exp_r / exp_r.sum(axis=-1, keepdims=True)
            leaf_vals = rk_probs @ RANK_UTILITY + 0.15 * np.tanh(delta_preds.astype(np.float64))
            for i, (m_idx, k_idx, _, _) in enumerate(leaf_records):
                values[m_idx, k_idx] = float(leaf_vals[i])

    return values, valid_mask, done_mask, rb_tile_type


def build_crn_particle_walls(base_env, particles: list, rng: np.random.Generator, is_v3: bool) -> list[list[int]]:
    """Construct CRN live-wall permutations preserving the exact 14-tile dead wall & dora slots."""
    base_wall = list(base_env.wall)
    base_doras = list(base_env.dora_indicators)
    dora_slot_map = {base_wall.index(d): d for d in base_doras if d in base_wall}
    particle_walls = []
    for part in particles:
        wall_live = list(part.wall_pool)
        rng.shuffle(wall_live)
        if is_v3 and len(wall_live) + len(dora_slot_map) == len(base_wall):
            it = iter(wall_live)
            p_wall = [dora_slot_map[idx] if idx in dora_slot_map else next(it)
                      for idx in range(len(base_wall))]
            particle_walls.append(p_wall)
        else:
            particle_walls.append(list(base_doras) + wall_live if is_v3 else wall_live + list(base_doras))
    return particle_walls


class V8FastMIBSAgent:
    """Phase-1 accelerated drop-in equivalent of ``V7MIBSAgent`` (fixed-K MIBS v3 with
    ``V8FastSystem1Agent`` + zero-copy leaf & rollout pipeline).
    """
    def __init__(
        self,
        checkpoint,
        config: MIBSConfig | None = None,
        device=None,
        *,
        precision: str | None = None,
        use_cuda_graph: bool = True,
        use_incremental_cache: bool = True,
        rollout_controller=None,
    ):
        self.cfg = config or MIBSConfig()
        use_cal = bool(self.cfg.use_calibration and self.cfg.search_version == 'v3')
        self.sys1 = V8FastSystem1Agent(
            checkpoint,
            device=device,
            use_calibration=use_cal,
            precision=precision,
            use_cuda_graph=use_cuda_graph,
            use_incremental_cache=use_incremental_cache,
        )
        self.rng = np.random.default_rng(self.cfg.seed)
        self.stats = MIBSStats()
        self._pending_discard = None
        self.last_trace = None
        self.rollout_controller = rollout_controller

    def reset_match(self, seat: int):
        self._pending_discard = None
        self.last_trace = None
        self.sys1.reset_cache()

    def _under_threat(self, view, info) -> bool:
        return (
            float(np.max(info.tenpai_prob)) >= self.cfg.tau_threat
            or (self.cfg.search_version in ('v2', 'v3')
                and any(declared for p, declared in enumerate(view.riichi_declared) if p != view.player_id))
        )

    def _should_trigger(self, view, info) -> bool:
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

    def _select_root_candidates(self, view, info, tile_risk=None) -> list[tuple[int, int]]:
        probs = info.policy_probs
        order = list(np.argsort(-probs))
        indices = info.indices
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

    def _ron_model_by_tile(self, view, info, rem_frac: float):
        from v8_sequential_mibs import V8SequentialMIBSAgent
        return V8SequentialMIBSAgent._ron_model_by_tile(self, view, info, rem_frac)

    def _public_yakuman_override_by_tile(self, view, seat: int) -> dict[int, float]:
        from v8_sequential_mibs import V8SequentialMIBSAgent
        return V8SequentialMIBSAgent._public_yakuman_override_by_tile(self, view, seat)

    def _opening_plan(self, base_env, view, cand: Candidate, tile_loss, info=None):
        if cand.kind == 'discard' and cand.tile is not None:
            return float(tile_loss[cand.tile // 4]), None
        if cand.kind not in ('riichi', 'chi', 'pon'):
            return 0.0, None

        pid = view.player_id
        probe = base_env.clone()
        obs = probe.get_observations()
        root = match_candidate_in_legal_v8(cand, obs[pid].legal_actions()) if pid in obs else None
        if root is None:
            return float('inf'), None
        actions = {pid: root}
        pass_cand = Candidate('pass', None, ())
        for seat, other in obs.items():
            if seat != pid and other.legal_actions():
                actions[seat] = match_candidate_in_legal_v8(pass_cand, other.legal_actions())
                if actions[seat] is None:
                    return float('inf'), None
        updated = probe.step(actions).get(pid)
        if updated is None:
            return float('inf'), None

        hand = list(updated.hand)
        discards = [a.tile for a in updated.legal_actions() if int(a.action_type) == 0]
        if not discards:
            return float('inf'), None

        visible = set(view.hand) | set(view.dora_indicators)
        visible.update(t for river in view.discards for t in river)
        visible.update(t for melds in view.melds for meld in melds for t in meld)
        unseen_counts = np.maximum(0, 4 - np.bincount([t // 4 for t in visible], minlength=34))
        avail_list = [int(x) for x in unseen_counts]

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

        own_river_types = {t // 4 for t in view.discards[pid]}
        has_melds_after = (cand.kind in ('chi', 'pon')) or (len(view.melds[pid]) > 0)
        under_threat = (self._under_threat(view, info) if info is not None
                        else bool(float(np.max(tile_loss)) >= 0.025))

        c_full = [0] * 34
        red_full = 0
        for t in hand:
            c_full[t // 4] += 1
            if t in RED_TILES:
                red_full += 1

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
                tt = tile // 4
                c_full[tt] -= 1
                shape_val = score_counts_34(c_full, red_full - int(is_red), avail_list)
                c_full[tt] += 1
            entries.append((tile, sh, loss, shape_val, is_red))

        min_sh = min(e[1] for e in entries)
        if cand.kind == 'riichi':
            best = min(entries, key=lambda e: (e[2] - 0.008 * e[3] + 0.003 * int(e[4]), int(e[4])))
        elif not under_threat:
            best = min(entries, key=lambda e: (e[1], -round(e[3], 3), round(e[2], 4), int(e[4])))
        else:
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

    def _build_base_env(self, mjai_log, pid: int):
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
        root_enc = self.sys1.last_encoded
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

        particle_walls = build_crn_particle_walls(base_env, particles, self.rng, is_v3)

        # Shadow env's mjai_log matches public current-kyoku history up to root
        root_abs = root_enc.abs_events
        root_dc = int((root_abs[:, 0] == 2).sum()) if len(root_abs) else 0

        values, valid_mask, done_mask, rb_tile_type = evaluate_particle_batch_v8(
            base_env=base_env,
            view=view,
            info=info,
            root_cands=root_cands,
            plans=plans,
            particles=particles,
            particle_walls=particle_walls,
            root_abs_events=root_abs,
            root_discard_count=root_dc,
            runner=self.sys1.runner,
            calibration=self.sys1.calibration,
            cfg=self.cfg,
            stats=self.stats,
            round_start_scores=round_start_scores,
            rem_frac=rem_frac,
            rollout_controller=self.rollout_controller,
        )

        K = len(particles)
        M = len(root_cands)
        raw_weights = np.array([p.weight for p in particles], dtype=np.float64)
        prior_w = self.cfg.effective_prior_weight()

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
                risk_pen = (-plans[cand_idx][0] if is_v2 else 0.0)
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
                    se = float(np.sqrt(var_d / max(n_eff - 1.0, 1.0)))
                else:
                    se = float('inf')
                ev['delta_q'] = float(dq)
                ev['paired_se'] = float(se)
                ev['z_score'] = float(dq / max(se, 1e-9)) if np.isfinite(se) else 0.0

            if is_v3 and best_cand_idx != sys1_eval['cand_idx'] and self.cfg.flip_z_threshold > 0.0:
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
