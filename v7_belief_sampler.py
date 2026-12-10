"""Zero-leakage 136-tile conserving particle belief sampler for v7 MIBS.

Constructs physically valid hidden-state particles (opponent concealed hands +
unseen wall) strictly from a restricted DecisionView and the v7 Neural Belief
Engine posteriors (owner_prob, tenpai_prob, wait_prob).

Key algorithmic innovation:
  - Capacitated Belief Sampling guarantees exact 136-tile physical conservation
    and exact opponent hand sizes (13 - 3 * len(melds)).
  - Belief-Guided Tenpai Projection repairs sampled hands for riichi (and
    sampled-tenpai) opponents via shanten-reducing swaps with the unseen wall
    pool weighted by the Belief Engine's predicted wait_prob & owner_prob,
    eliminating the classic PIMC failure where a riichi opponent is sampled as
    non-tenpai and deal-in danger vanishes.
"""
from dataclasses import dataclass
import numpy as np

from riichienv import HandEvaluator, calculate_shanten


@dataclass
class BeliefParticle:
    hands: list[list[int]]   # length 4: physical tile IDs per absolute seat
    wall_pool: list[int]     # remaining unseen physical tile IDs (live + unseen dead wall)
    weight: float            # importance weight
    opp_is_tenpai: tuple[bool, bool, bool]  # relative seats 1, 2, 3


def known_physical_tiles(view):
    """Return the set of all publicly visible + own concealed physical tile IDs."""
    known = set(view.hand) | set(view.dora_indicators)
    for river in view.discards:
        known.update(river)
    for melds in view.melds:
        for m in melds:
            known.update(m)
    return known


def _waits_for_concealed(hand, has_melds):
    """Return list of winning wait tile types (0..33) for any 3k+1 tenpai concealed hand."""
    if not has_melds:
        return HandEvaluator(hand, []).get_waits()
    # For open hands (10, 7, 4, 1 concealed tiles), test unique tile types with <4 in hand
    counts = [0] * 34
    for t in hand:
        counts[t // 4] += 1
    waits = []
    for tt in range(34):
        if counts[tt] < 4 and calculate_shanten(hand + [4 * tt]) == -1:
            waits.append(tt)
    return waits


def _repair_hand_to_tenpai(hand, wall_pool, river_types, has_melds, owner_probs_opp, wait_probs_opp, rng, max_swaps=12):
    """Project a concealed opponent hand (closed or open) to tenpai (shanten == 0)
    via exact shanten-reducing swaps with wall_pool, weighted by owner_probs &
    wait_probs, strictly preserving the physical multiset (hand U wall_pool).
    """
    hand = list(hand)
    wall = list(wall_pool)
    cur_shanten = calculate_shanten(hand)
    if cur_shanten <= 0:
        return hand, wall, True

    for _ in range(max_swaps):
        if cur_shanten <= 0 or not wall:
            break
        # 1. Identify tiles whose removal keeps shanten minimal (isolated / non-core tiles)
        sh12 = []
        min_sh12 = 99
        for i in range(len(hand)):
            s = calculate_shanten(hand[:i] + hand[i + 1:])
            sh12.append(s)
            if s < min_sh12:
                min_sh12 = s
        drop_cands = [i for i, s in enumerate(sh12) if s == min_sh12]
        drop_w = np.array([1.0 / (float(owner_probs_opp[hand[i] // 4]) + 0.05) for i in drop_cands], dtype=np.float64)
        drop_w /= drop_w.sum()
        di = drop_cands[int(rng.choice(len(drop_cands), p=drop_w))]
        base_sub = hand[:di] + hand[di + 1:]

        # 2. Group wall indices by unique tile type (<= 34 Rust calls!)
        by_type = {}
        for wi, tid in enumerate(wall):
            tt = tid // 4
            if tt not in by_type:
                by_type[tt] = wi

        improving_wi = []
        improving_w = []
        for tt, wi in by_type.items():
            trial = base_sub + [wall[wi]]
            sh = calculate_shanten(trial)
            if sh < cur_shanten:
                weight = float(owner_probs_opp[tt]) + 1e-3
                if sh == 0:
                    waits = _waits_for_concealed(trial, has_melds)
                    if not waits or any(w in river_types for w in waits):
                        continue
                    wait_match = float(np.mean([wait_probs_opp[w] for w in waits]))
                    weight *= (wait_match + 1e-3)
                improving_wi.append(wi)
                improving_w.append(weight)

        if not improving_wi:
            break
        pw = np.asarray(improving_w, dtype=np.float64)
        pw /= pw.sum()
        chosen_wi = improving_wi[int(rng.choice(len(improving_wi), p=pw))]
        old_tile = hand[di]
        hand[di] = wall[chosen_wi]
        wall[chosen_wi] = old_tile
        cur_shanten = calculate_shanten(hand)

    return hand, wall, (cur_shanten <= 0)


def particle_effective_sample_size(particles):
    """Compute Kong's Effective Sample Size ESS = 1 / sum_k w_k^2 on normalized weights."""
    if not particles:
        return 0.0
    w = np.array([p.weight for p in particles], dtype=np.float64)
    s = float(w.sum())
    if s <= 0.0:
        return float(len(particles))
    w = w / s
    return float(1.0 / max(float(np.sum(w * w)), 1e-12))


def sample_belief_particles(
    view,
    owner_prob,
    tenpai_prob,
    wait_prob,
    num_particles=16,
    rng=None,
    project_tenpai=True,
    stratified_tenpai=True,
    legacy_wait_reweight=False,
):
    """Sample `num_particles` physically consistent hidden-state worlds strictly from
    DecisionView + v7 Neural Belief Engine posteriors.

    Args:
      view: restricted DecisionView
      owner_prob: (34, 4) float probabilities for [opp1, opp2, opp3, wall]
      tenpai_prob: (3,) float predicted tenpai probabilities for [opp1, opp2, opp3]
      wait_prob: (3, 34) float predicted legal ron wait probabilities
      num_particles: number of particles K
      rng: numpy Generator
      project_tenpai: whether to project riichi & sampled-tenpai opponents to real tenpai
      stratified_tenpai: stratify Bernoulli tenpai draws across K particles to cut variance
      legacy_wait_reweight: retain v1/v2 post-hoc wait_prob multiplication ONLY for historical replay
    """
    if rng is None:
        rng = np.random.default_rng()

    pid = view.player_id
    known = known_physical_tiles(view)
    unknown = np.array(sorted(set(range(136)) - known), dtype=np.int64)

    rel_seats = [(pid + r) % 4 for r in range(1, 4)]
    opp_needs = [13 - 3 * len(view.melds[p]) for p in rel_seats]
    wall_need = len(unknown) - sum(opp_needs)
    if wall_need < 0:
        raise ValueError(f'Impossible tile conservation: unknown={len(unknown)} < opp_needs={opp_needs}')

    # Ensure strictly positive probabilities
    probs = np.clip(np.asarray(owner_prob, dtype=np.float64), 1e-4, 1.0)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    tenpai_p = np.clip(np.asarray(tenpai_prob, dtype=np.float64), 0.0, 1.0)
    wait_p = np.clip(np.asarray(wait_prob, dtype=np.float64), 1e-4, 1.0)

    river_types_by_seat = {p: {t // 4 for t in view.discards[p]} for p in rel_seats}
    # Note: HandEvaluator takes riichienv Meld objects; for open-hand shanten check,
    # calculate_shanten operates directly on concealed tiles (works for 13, 10, 7, 4, 1 tiles!)
    particles = []

    # Pre-extract pure-Python float rows for ultra-fast inner sampling loop
    p_rows = [(float(probs[t, 0]), float(probs[t, 1]), float(probs[t, 2]), float(probs[t, 3])) for t in range(34)]
    unk_list = [int(t) for t in unknown]
    n_unk = len(unk_list)

    # Independent stratified quantiles u_{r, k} in [0, 1) per opponent r:
    # strictly unbiased marginal P(u_{r, k} < p) = p with near-zero count variance.
    if stratified_tenpai and num_particles > 1:
        strat_u = np.empty((3, num_particles), dtype=np.float64)
        for r in range(3):
            perm_r = rng.permutation(num_particles)
            strat_u[r] = (perm_r + rng.random(num_particles)) / float(num_particles)
    else:
        strat_u = None

    for k_idx in range(num_particles):
        c0, c1, c2, c3 = opp_needs[0], opp_needs[1], opp_needs[2], wall_need
        b0, b1, b2, b3 = [], [], [], []
        order = rng.permutation(n_unk)
        u_vals = rng.random(n_unk)
        for step_i in range(n_unk):
            tid = unk_list[int(order[step_i])]
            pr0, pr1, pr2, pr3 = p_rows[tid // 4]
            w0 = pr0 * c0
            w1 = pr1 * c1
            w2 = pr2 * c2
            w3 = pr3 * c3
            s = w0 + w1 + w2 + w3
            u = float(u_vals[step_i]) * s
            if u < w0:
                b0.append(tid); c0 -= 1
            elif u < w0 + w1:
                b1.append(tid); c1 -= 1
            elif u < w0 + w1 + w2:
                b2.append(tid); c2 -= 1
            elif c3 > 0:
                b3.append(tid); c3 -= 1
            elif c0 > 0:
                b0.append(tid); c0 -= 1
            elif c1 > 0:
                b1.append(tid); c1 -= 1
            else:
                b2.append(tid); c2 -= 1
        buckets = [b0, b1, b2, b3]

        wall_pool = buckets[3]
        opp_tenpai_flags = []
        log_weight = 0.0

        for r in range(3):
            seat = rel_seats[r]
            has_melds = len(view.melds[seat]) > 0
            must_tenpai = bool(view.riichi_declared[seat])
            u_tp = float(strat_u[r, k_idx]) if strat_u is not None else float(rng.random())
            want_tenpai = must_tenpai or (project_tenpai and u_tp < tenpai_p[r])
            if project_tenpai and want_tenpai:
                buckets[r], wall_pool, is_tp = _repair_hand_to_tenpai(
                    buckets[r], wall_pool, river_types_by_seat[seat], has_melds,
                    probs[:, r], wait_p[r], rng,
                )
                # Second-chance retry from a fresh swap trajectory if a riichi hand stalled
                if must_tenpai and not is_tp and wall_pool:
                    buckets[r], wall_pool, is_tp = _repair_hand_to_tenpai(
                        buckets[r], wall_pool, river_types_by_seat[seat], has_melds,
                        probs[:, r], wait_p[r], rng, max_swaps=16,
                    )
            else:
                is_tp = calculate_shanten(buckets[r]) <= 0
            opp_tenpai_flags.append(bool(is_tp))

            # NOTE: In v1/v2, multiplying ONLY is_tp particles by avg_wp (<0.1) crushed
            # damaten/meld-tenpai weights relative to non-tenpai (weight 1.0) and double-counted
            # wait_prob already sampled inside _repair_hand_to_tenpai. Disabled by default in v3.
            if legacy_wait_reweight and is_tp:
                waits = _waits_for_concealed(buckets[r], has_melds)
                if waits:
                    avg_wp = float(np.mean([wait_p[r, w] for w in waits]))
                    log_weight += float(np.log(max(avg_wp, 1e-3)))

        hands = [None] * 4
        hands[pid] = list(view.hand)
        for r, seat in enumerate(rel_seats):
            hands[seat] = buckets[r]

        # Strict 136-tile conservation check
        all_tiles = set(known) | set(wall_pool)
        for r in range(3):
            all_tiles.update(buckets[r])
        if len(all_tiles) != 136:
            raise AssertionError(f'Particle tile conservation failed: {len(all_tiles)}')

        particles.append(BeliefParticle(
            hands=hands,
            wall_pool=wall_pool,
            weight=float(np.exp(np.clip(log_weight, -10.0, 10.0))),
            opp_is_tenpai=tuple(opp_tenpai_flags),
        ))

    # Normalize particle weights
    total_w = sum(p.weight for p in particles)
    if total_w > 0:
        for p in particles:
            p.weight /= total_w
    else:
        for p in particles:
            p.weight = 1.0 / len(particles)

    return particles
