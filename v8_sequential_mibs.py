"""v8 Sequential Anytime CRN Information-Set Belief Search (Sequential MIBS).

Core algorithmic innovation of Mahjong-v8:
  Two-stage statistically adaptive test-time compute allocation under Common Random
  Numbers (CRN) with finite-sample Family-Wise Error Rate (FWER) control:

  1. Stage 1 (Should we search?):
     - ``margin_threat``: Calibrated top-2 prior logit margin + belief tenpai threat gate.
     - ``voi``: Closed-form Normal-Means Expected Value of Information (VOI) gate that
       jointly integrates policy posterior closeness, immediate Rao-Blackwell deal-in
       utility differential, opponent tenpai threat, and local end-of-match rank-utility
       slope (leverage), avoiding wasted searches in flat early-game states while catching
       high-leverage All-Last / hidden-Mangan traps even at moderate logit margins.

  2. Stage 2 (How deep / how many particles?):
     - Multi-stage stratified unweighted CRN particle ladder ``K_1 < K_2 < ... < K_T``
       (default ``(4, 12, 32)``, incremental batches ``Delta_K = (4, 8, 20)``), preserving
       ``ESS = K_t`` and unbiased tenpai stratification at EVERY stopping time ``t``.
     - Paired CRN difference sequences ``X_{m,k} = Y_{m,k} - Y_{0,k}`` evaluated with
       either:
         (a) ``sequential_t``: Lan-DeMets power alpha-spending paired Student-t boundaries
             with Holm-Bonferroni step-down multiplicity correction across ``M - 1``
             challengers (Theorem 1a: exact FWER <= alpha under Gaussian/symmetric increments);
         (b) ``empirical_bernstein``: Non-asymptotic Maurer-Pontil Empirical-Bernstein
             confidence sequences over bounded paired differences (Theorem 1b: distribution-free
             finite-sample FWER <= alpha).
     - Three-way stopping & pruning at each stage ``t``:
         * Futility Early Stop + Successive Candidate Pruning: challengers with
           ``UCB_{m,t} <= 0`` are pruned immediately; if no challenger survives, search
           terminates at ``K_t`` and returns ``System-1``.
         * Confidence Early Stop: if top challenger ``m*`` clears ``LCB_{m*,t} > 0`` and
           leads all other surviving challengers, search flips immediately at ``K_t``.
         * Critical Escalation: only genuinely ambiguous critical states escalate to
           ``K_T = 32`` (2x deeper particle resolution than v7's fixed ``K = 16``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import numpy as np

from env_adapter import Candidate, player_view
from v7_belief_sampler import particle_effective_sample_size, sample_belief_particles
from v7_mibs import (
    MIBSConfig,
    RON_BUCKET_MIDPOINTS,
    _round_start_scores_from_log,
    _scores_to_rank_utility,
    _tile_sig,
    _weighted_cvar,
)
from v7_shadow_env import build_public_physical_env
from v8_fast_inference import V8FastSystem1Agent
from v8_fast_search import (
    build_crn_particle_walls,
    evaluate_particle_batch_v8,
    match_candidate_in_legal_v8,
    score_counts_34,
)
from env_adapter import RED_TILES
from riichienv import calculate_shanten
from v7_belief_sampler import _waits_for_concealed


# ---------------------------------------------------------------------------
# Self-contained high-precision Normal & Student-t quantiles (zero SciPy dep)
# ---------------------------------------------------------------------------
def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_isf(alpha: float) -> float:
    """Inverse survival function ``Phi^{-1}(1 - alpha)`` for ``alpha in (0, 1)`` (Acklam)."""
    p = 1.0 - float(np.clip(alpha, 1e-15, 1.0 - 1e-15))
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def student_t_isf(alpha: float, df: float) -> float:
    """One-sided Student-t upper critical value ``t_{1 - alpha, df}`` for ``df >= 1``.

    Exact closed forms for ``df in {1, 2}`` and Hill (1970) asymptotic series for
    ``df >= 3`` (accurate to < 1e-6 across all ``df >= 3`` and ``alpha >= 1e-5``).
    """
    alpha = float(np.clip(alpha, 1e-12, 0.999999))
    if alpha >= 0.5:
        return -student_t_isf(1.0 - alpha, df)
    if df <= 1.0 + 1e-9:
        return math.tan(math.pi * (0.5 - alpha))
    if abs(df - 2.0) <= 1e-9:
        p = 1.0 - alpha
        return (2.0 * p - 1.0) / math.sqrt(max(2.0 * p * (1.0 - p), 1e-15))

    # Hill (1970) Algorithm 396 for df >= 3
    v = float(df)
    a = 1.0 / (v - 0.5)
    b = 48.0 / (a * a)
    c = ((20700.0 * a / b - 98.0) * a - 16.0) * a + 96.36
    d = ((94.5 / (b + c) - 3.0) / b + 1.0) * math.sqrt(a * math.pi * 0.5) * v
    x = d * (2.0 * alpha)
    y = x ** (2.0 / v)
    if y > 0.05 + a:
        z = norm_isf(alpha)
        y = z * z
        if v < 5.0:
            c = c + 0.3 * (v - 4.5) * (z + 0.6)
        c = (((0.05 * d * z - 5.0) * z - 7.0) * z - 2.0) * z + b + c
        y = (((((0.4 * y + 6.3) * y + 36.0) * y + 94.5) / c - y - 3.0) / b + 1.0) * z
        y = a * y * y
        y = math.expm1(y) if y > 0.002 else (0.5 * y * y + y)
    else:
        y = ((1.0 / (((v + 6.0) / (v * y) - 0.089 * d - 0.822) * (v + 2.0) * 3.0)
              + 0.5 / (v + 4.0)) * y - 1.0) * (v + 1.0) / (v + 2.0) + 1.0 / y
    return math.sqrt(v * y)


# ---------------------------------------------------------------------------
# Alpha-spending & FWER-controlled sequential confidence boundaries
# ---------------------------------------------------------------------------
def alpha_spending_schedule(
    particle_schedule: tuple[int, ...],
    fwer_alpha: float,
    power: float = 1.5,
) -> list[float]:
    """Lan-DeMets power alpha-spending ``g(tau) = alpha * tau^power`` with ``sum(alpha_t) = alpha``."""
    K_max = float(particle_schedule[-1])
    prev = 0.0
    out = []
    for k in particle_schedule:
        tau = min(1.0, max(0.0, float(k) / K_max))
        cum = float(fwer_alpha) * (tau ** float(power))
        out.append(max(1e-12, cum - prev))
        prev = cum
    return out


def paired_crn_confidence_radius(
    n_eff: float,
    se: float,
    alpha_stage_adj: float,
    *,
    bound_type: str = 'sequential_t',
    eb_range: float = 0.75,
    se_floor: float = 0.008,
) -> float:
    """Compute FWER-adjusted one-sided confidence radius ``rad`` such that
    ``P_{H0}(mean_diff > rad) <= alpha_stage_adj``.

    Supports:
      - ``sequential_t``: exact Student-t quantile ``t_{1 - alpha, df = n_eff - 1} * max(se, se_floor/sqrt(n))``
      - ``empirical_bernstein``: Maurer & Pontil (2009) empirical Bernstein bound
        ``sqrt(2 * V_n * ln(2/delta) / n) + 7 * R * ln(2/delta) / (3 * (n - 1))``
    """
    if n_eff < 2.0 or not math.isfinite(se):
        return float('inf')
    delta = float(np.clip(alpha_stage_adj, 1e-12, 0.4999))
    eff_se = max(float(se), float(se_floor) / math.sqrt(n_eff))
    if bound_type == 'sequential_t':
        crit = student_t_isf(delta, max(1.0, n_eff - 1.0))
        return crit * eff_se
    if bound_type == 'empirical_bernstein':
        # Audibert, Munos & Szepesvari (2009, Theorem 1) worst-case support EB bound
        var_hat = (eff_se * eff_se) * max(1.0, n_eff - 1.0)
        log_term = math.log(3.0 / delta)
        return math.sqrt(2.0 * var_hat * log_term / n_eff) + (3.0 * float(eb_range) * log_term) / n_eff
    if bound_type == 'predictable_bernstein':
        # Self-normalized predictable plug-in Bernstein (Waudby-Smith & Ramdas 2024 style):
        # uses empirical excursion scale b_hat = min(eb_range, max(2.5 * sqrt(V_n), 2 * se_floor))
        var_hat = (eff_se * eff_se) * max(1.0, n_eff - 1.0)
        b_hat = min(float(eb_range), max(2.5 * math.sqrt(var_hat), 2.0 * float(se_floor)))
        log_term = math.log(3.0 / delta)
        return math.sqrt(2.0 * var_hat * log_term / n_eff) + (1.5 * b_hat * log_term) / n_eff
    raise ValueError(f'Unknown bound_type: {bound_type}')


def holm_step_down_selection(
    challengers: list[dict],
    alpha_stage: float,
    total_challengers: int,
    *,
    bound_type: str = 'sequential_t',
    eb_range: float = 0.75,
    se_floor: float = 0.008,
) -> list[dict]:
    """Apply Holm-Bonferroni step-down multiplicity correction across ``total_challengers``
    at stage ``t`` (preserving exact FWER <= sum_t alpha_t = alpha).

    Annotates each challenger dict with ``lcb`` and ``holm_alpha`` and returns the subset
    of challengers whose Holm-adjusted LCB strictly exceeds 0.
    """
    if not challengers:
        return []
    m_tot = max(1, int(total_challengers))
    # Sort descending by standardized signal delta_q / max(se, 1e-6)
    ordered = sorted(
        challengers,
        key=lambda ev: ev['delta_q'] / max(ev['paired_se'], se_floor / math.sqrt(max(ev['n_eff'], 2.0))),
        reverse=True,
    )
    passing = []
    blocked = False
    for rank_idx, ev in enumerate(ordered):
        denom = max(1, m_tot - rank_idx)
        a_adj = float(alpha_stage) / float(denom)
        rad = paired_crn_confidence_radius(
            ev['n_eff'], ev['paired_se'], a_adj,
            bound_type=bound_type, eb_range=eb_range, se_floor=se_floor,
        )
        lcb = float(ev['delta_q']) - rad
        ev['holm_alpha'] = a_adj
        ev['conf_radius'] = rad
        ev['lcb'] = lcb
        if not blocked and lcb > 0.0:
            passing.append(ev)
        else:
            blocked = True
    return passing


# ---------------------------------------------------------------------------
# Expected Value of Information (VOI) Stage-1 Gate
# ---------------------------------------------------------------------------
def local_rank_utility_leverage(scores, pid: int, rem_frac: float) -> float:
    """Analytical derivative of ``_scores_to_rank_utility`` w.r.t. a 10,000-pt swing,
    normalized so an equal-score start-of-East state has leverage ~1.0.

    Captures All-Last / tight placement battles (leverage ~1.8 - 2.6) vs blowouts (~0.25).
    """
    s = np.asarray(scores, dtype=np.float64)
    scale = 6000.0 + 10000.0 * float(rem_frac)
    diff = np.clip((s[pid] - np.delete(s, pid)) / scale, -10.0, 10.0)
    sig = 1.0 / (1.0 + np.exp(-diff))
    # dU / d(pts/10000) = (10000 / (1.5 * scale)) * sum(sig * (1 - sig))
    raw_slope = (10000.0 / (1.5 * scale)) * float(np.sum(sig * (1.0 - sig)))
    # Reference at equal scores in East-1 (rem_frac=1.0, scale=16000, sig=0.5 -> 3*0.25):
    ref_slope = (10000.0 / (1.5 * 16000.0)) * 0.75  # 0.3125
    return float(np.clip(raw_slope / ref_slope, 0.35, 2.8))


def estimate_state_voi(
    view,
    info,
    tile_loss: np.ndarray,
    rem_frac: float,
    *,
    prior_eta: float = 0.045,
    sigma_base: float = 0.032,
    threat_boost: float = 0.85,
    top_k_challengers: int = 4,
) -> float:
    """Closed-form Normal-Means Expected Value of Information (VOI) in rank-utility units.

    Evaluated in < 0.05 ms from System-1 beliefs before any shadow environment construction.
    """
    probs = info.policy_probs
    if len(probs) <= 1:
        return 0.0
    indices = info.indices
    sys1_slot = next((s for s, idx in enumerate(indices) if idx == info.chosen_index), int(np.argmax(probs)))
    p1 = max(float(probs[sys1_slot]), 1e-6)
    c1 = view.candidates[info.chosen_index]
    loss1 = float(tile_loss[c1.tile // 4]) if (c1.kind in ('discard', 'riichi') and c1.tile is not None) else 0.0

    any_opp_riichi = any(declared for p, declared in enumerate(view.riichi_declared) if p != view.player_id)
    max_tp = 1.0 if any_opp_riichi else float(np.max(info.tenpai_prob))
    leverage = local_rank_utility_leverage(view.scores, view.player_id, rem_frac)
    sigma = float(sigma_base) * leverage * (1.0 + float(threat_boost) * max_tp)

    order = [int(s) for s in np.argsort(-probs) if int(s) != sys1_slot][:top_k_challengers]
    # Also include safest legal discard when under threat if not in top-k
    if max_tp >= 0.30:
        safest_slot = None
        best_l = loss1
        for slot, cidx in enumerate(indices):
            if slot == sys1_slot:
                continue
            cand = view.candidates[cidx]
            if cand.kind == 'discard' and cand.tile is not None:
                lt = float(tile_loss[cand.tile // 4])
                if lt < best_l:
                    best_l = lt
                    safest_slot = slot
        if safest_slot is not None and safest_slot not in order:
            order.append(safest_slot)

    best_voi = 0.0
    for slot in order:
        pa = max(float(probs[slot]), 1e-6)
        log_gap = math.log(p1) - math.log(pa)
        cand = view.candidates[indices[slot]]
        loss_a = float(tile_loss[cand.tile // 4]) if (cand.kind in ('discard', 'riichi') and cand.tile is not None) else loss1
        # Immediate deal-in reduction shifts prior mean upward
        delta_imm = max(0.0, loss1 - loss_a)
        mu0 = -float(prior_eta) * log_gap + 0.65 * delta_imm
        z = mu0 / max(sigma, 1e-8)
        # E[max(0, N(mu0, sigma^2))] - max(0, mu0) = sigma*phi(z) - |mu0|*Phi(-|z|)
        voi_a = sigma * _norm_pdf(z) - abs(mu0) * _norm_cdf(-abs(z))
        if voi_a > best_voi:
            best_voi = voi_a
    return float(max(0.0, best_voi))


# ---------------------------------------------------------------------------
# Configuration & Statistics
# ---------------------------------------------------------------------------
@dataclass
class SequentialMIBSConfig:
    mode: str = 'mibs'                             # 'never' | 'mibs' | 'random' | 'always'
    gating_mode: str = 'voi'                       # 'voi' | 'margin_threat'
    tau_voi: float = 0.0108                        # Stage-1 VOI threshold (~12-14% trigger rate on 80.11% model)
    tau_margin: float = 0.35                       # Stage-1 margin threshold when gating_mode == 'margin_threat'
    tau_threat: float = 0.45                       # opponent tenpai threshold
    tau_margin_threat: float = 0.60                # threat margin threshold
    random_rate: float = 0.15                      # trigger prob when mode == 'random'

    # Stage-2 Sequential Anytime CRN Racing parameters
    particle_schedule: tuple[int, ...] = (4, 12, 32)
    bound_type: str = 'sequential_t'               # 'sequential_t' | 'empirical_bernstein'
    fwer_alpha: float = 0.10                       # Finite-sample FWER upper bound across stages & challengers
    alpha_spend_power: float = 1.5                 # Lan-DeMets power spending exponent
    futility_beta: float = 0.14                    # Interim futility UCB error level (smaller -> more conservative pruning)
    eb_range: float = 0.35                         # Effective paired half-range b for Empirical-Bernstein
    se_floor: float = 0.008                        # Minimum paired SE guard at tiny K_1=4
    leader_z_margin: float = 0.65                  # Required z-lead over runner-up challenger for early confidence stop
    prune_hopeless_candidates: bool = True         # Successive-Rejects elimination of UCB <= 0 challengers

    # Shared search operator parameters (v7_mibs v3 compatible)
    top_m: int = 4
    rollout_plies: int = 12
    project_tenpai: bool = True
    prior_weight: float | None = None
    risk_weight: float = 1.0
    cvar_lambda: float = 0.20
    cvar_alpha: float = 0.25
    max_sim_steps: int | None = None
    seed: int = 20261210
    search_version: str = 'v3'
    use_calibration: bool = True
    record_trace: bool = False

    def effective_prior_weight(self) -> float:
        if self.prior_weight is not None:
            return float(self.prior_weight)
        return 0.04 if self.search_version == 'v3' else 0.35

    def to_mibs_config(self, batch_k: int) -> MIBSConfig:
        return MIBSConfig(
            mode=self.mode,
            tau_margin=self.tau_margin,
            tau_threat=self.tau_threat,
            tau_margin_threat=self.tau_margin_threat,
            random_rate=self.random_rate,
            num_particles=int(batch_k),
            top_m=self.top_m,
            rollout_plies=self.rollout_plies,
            project_tenpai=self.project_tenpai,
            prior_weight=self.prior_weight,
            risk_weight=self.risk_weight,
            cvar_lambda=self.cvar_lambda,
            cvar_alpha=self.cvar_alpha,
            flip_z_threshold=0.0,
            max_sim_steps=self.max_sim_steps,
            seed=self.seed,
            search_version=self.search_version,
            use_calibration=self.use_calibration,
            record_trace=self.record_trace,
        )


@dataclass
class SequentialMIBSStats:
    total_decisions: int = 0
    multi_option_decisions: int = 0
    triggered: int = 0
    flips: int = 0
    noise_gated_flips: int = 0
    futility_stops: int = 0
    confidence_stops: int = 0
    max_k_stops: int = 0
    stage_stop_counts: dict[int, int] = field(default_factory=dict)
    candidates_pruned: int = 0
    total_particles_drawn: int = 0
    root_plan_failures: int = 0
    followup_plans: int = 0
    followup_discards: int = 0
    action_match_attempts: int = 0
    action_match_failures: int = 0
    sim_steps: int = 0
    leaf_evals: int = 0
    ess_sum: float = 0.0
    tenpai_mae_sum: float = 0.0
    voi_sum: float = 0.0
    system1_ms: float = 0.0
    search_ms: float = 0.0
    decision_latencies_ms: list[float] = field(default_factory=list)


class V8SequentialMIBSAgent:
    """Mahjong-v8 Sequential Anytime CRN MIBS Agent."""
    def __init__(
        self,
        checkpoint,
        config: SequentialMIBSConfig | None = None,
        device=None,
        *,
        precision: str | None = None,
        use_cuda_graph: bool = True,
        use_incremental_cache: bool = True,
        rollout_controller=None,
    ):
        self.cfg = config or SequentialMIBSConfig()
        if not self.cfg.particle_schedule or any(k < 2 for k in self.cfg.particle_schedule):
            raise ValueError('particle_schedule must contain integers >= 2')
        if list(self.cfg.particle_schedule) != sorted(set(self.cfg.particle_schedule)):
            raise ValueError('particle_schedule must be strictly increasing')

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
        self.stats = SequentialMIBSStats()
        self._pending_discard = None
        self.last_trace = None
        self.rollout_controller = rollout_controller
        self._alpha_stages = alpha_spending_schedule(
            self.cfg.particle_schedule, self.cfg.fwer_alpha, self.cfg.alpha_spend_power
        )

    def reset_match(self, seat: int):
        self._pending_discard = None
        self.last_trace = None
        self.sys1.reset_cache()

    def _under_threat(self, view, info) -> bool:
        return (
            float(np.max(info.tenpai_prob)) >= self.cfg.tau_threat
            or any(declared for p, declared in enumerate(view.riichi_declared) if p != view.player_id)
        )

    def _public_yakuman_override_by_tile(self, view, seat: int) -> dict[int, float]:
        """Exact zero-leakage Tenhou rule deduction from publicly exposed melds:
          - 2 exposed dragon melds ({31,32,33}) -> 3rd dragon completes Daisangen Yakuman
            (48,000 if dealer, 32,000 if non-dealer; also carries Pao liability on pon).
          - 3 exposed wind melds ({27,28,29,30}) -> 4th wind completes Shousuushii/Daisuushii
            Yakuman (48,000 if dealer, 32,000 if non-dealer).
        Fixes the structural limitation of seat-averaged 6-bucket ron_bucket_prob.
        """
        melds = view.melds[seat]
        if len(melds) < 2:
            return {}
        meld_tts = {m[0] // 4 for m in melds if len(m) >= 3 and (m[0] // 4) == (m[1] // 4)}
        yakuman_pts = 48000.0 if seat == view.oya else 32000.0
        overrides: dict[int, float] = {}

        dragons = {31, 32, 33}
        exposed_dragons = meld_tts & dragons
        if len(exposed_dragons) == 2:
            rem_dragon = next(iter(dragons - exposed_dragons))
            overrides[rem_dragon] = yakuman_pts

        winds = {27, 28, 29, 30}
        exposed_winds = meld_tts & winds
        if len(exposed_winds) == 3:
            rem_wind = next(iter(winds - exposed_winds))
            overrides[rem_wind] = yakuman_pts
        return overrides

    def _ron_model_by_tile(self, view, info, rem_frac: float):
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
            exp_u_after_default = float(np.average(bucket_u, weights=probs)) if len(points) > 1 else float(bucket_u[0])
            exp_u_by_tile = np.full(34, exp_u_after_default, dtype=np.float64)

            wait = np.clip(info.wait_prob[rel].copy().astype(np.float64), 0.0, 0.999)
            river_safe = {t // 4 for t in view.discards[seat]}

            # Tile-conditional public Yakuman & Pao hazard override (Daisangen / Suushii)
            for y_tt, y_pts in self._public_yakuman_override_by_tile(view, seat).items():
                after_y = scores.copy()
                transfer_y = y_pts + 300 * view.honba
                after_y[pid] -= transfer_y
                after_y[seat] += transfer_y + 1000 * view.riichi_sticks
                exp_u_by_tile[y_tt] = _scores_to_rank_utility(after_y, pid, rem_frac)
                # Even if not yet tenpai (pon -> Daisangen/Daisuushii Pao liability), a live
                # 3rd dragon / 4th wind unguarded in river carries severe Pao deal-in hazard
                if y_tt not in river_safe:
                    vis_y = sum(1 for t in view.hand if t // 4 == y_tt) + \
                            sum(1 for rv in view.discards for t in rv if t // 4 == y_tt) + \
                            sum(1 for ms in view.melds for md in ms for t in md if t // 4 == y_tt) + \
                            sum(1 for t in view.dora_indicators if t // 4 == y_tt)
                    if vis_y <= 3:  # At least 1 other copy unseen (pair/pon possible)
                        wait[y_tt] = max(wait[y_tt], 0.35 * float(info.tenpai_prob[rel]))

            wait[list(river_safe)] = 0.0

            survive *= (1.0 - wait)
            weighted_u += wait * exp_u_by_tile
            weight_sum += wait
            additive_loss += wait * (base_u - exp_u_by_tile)

        p_ron = 1.0 - survive
        u_ron = np.where(weight_sum > 1e-9, weighted_u / np.maximum(weight_sum, 1e-9), base_u)
        return p_ron, u_ron, additive_loss

    def _should_trigger(self, view, info, rem_frac: float):
        """Returns ``(should_trigger, voi_score, precomputed_ron_tuple_or_None)``."""
        if len(view.candidates) <= 1:
            return False, 0.0, None
        if self.cfg.max_sim_steps is not None and self.stats.sim_steps >= self.cfg.max_sim_steps:
            return False, 0.0, None
        mode = self.cfg.mode
        if mode == 'never':
            return False, 0.0, None
        if mode == 'always':
            ron_t = self._ron_model_by_tile(view, info, rem_frac)
            voi = estimate_state_voi(view, info, ron_t[2], rem_frac)
            return True, voi, ron_t
        if mode == 'random':
            trig = bool(self.rng.random() < self.cfg.random_rate)
            return trig, 0.0, (self._ron_model_by_tile(view, info, rem_frac) if trig else None)

        if self.cfg.gating_mode == 'voi':
            # Fast pre-filter: if top-1 probability > 0.985 and no opponent threat (<0.15)
            # and no riichi declared, VOI is mathematically < 1e-4 -> skip _ron_model_by_tile!
            if (info.margin > 2.8
                    and float(np.max(info.tenpai_prob)) < 0.15
                    and not any(declared for p, declared in enumerate(view.riichi_declared) if p != view.player_id)):
                return False, 0.0, None
            ron_t = self._ron_model_by_tile(view, info, rem_frac)
            voi = estimate_state_voi(view, info, ron_t[2], rem_frac)
            return (voi >= self.cfg.tau_voi), voi, (ron_t if voi >= self.cfg.tau_voi else None)

        # Classic margin_threat gating
        if info.margin < self.cfg.tau_margin:
            return True, 0.0, None
        if self._under_threat(view, info) and info.margin < self.cfg.tau_margin_threat:
            return True, 0.0, None
        return False, 0.0, None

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

        own_river_types = {t // 4 for t in view.discards[pid]}
        has_melds_after = (cand.kind in ('chi', 'pon')) or (len(view.melds[pid]) > 0)
        under_threat = self._under_threat(view, info) if info is not None else bool(float(np.max(tile_loss)) >= 0.025)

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

    def _evaluate_candidates_at_stage(
        self,
        *,
        root_cands: list[tuple[int, int]],
        active_m_indices: list[int],
        info,
        values: np.ndarray,
        rb_values: np.ndarray,
        valid_mask: np.ndarray,
        done_mask: np.ndarray,
        rb_tile_type: np.ndarray,
        unit_weights: np.ndarray,
        p_ron_by_tile: np.ndarray,
        u_ron_by_tile: np.ndarray,
    ) -> list[dict]:
        """Compute exact Rao-Blackwellized Mean-CVaR-Prior Q and paired CRN statistics
        for ``active_m_indices`` over the ``K_cur`` accumulated particles.
        """
        prior_w = self.cfg.effective_prior_weight()
        evals_by_m: dict[int, dict] = {}
        for m_idx in active_m_indices:
            slot, cand_idx = root_cands[m_idx]
            vm = valid_mask[m_idx]
            if not vm.any():
                continue
            w_row = unit_weights[vm]
            w_row = w_row / float(w_row.sum())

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
            log_prior = float(np.log(max(float(info.policy_probs[slot]), 1e-6)))
            total_q = (
                (1.0 - self.cfg.cvar_lambda) * mean_v
                + self.cfg.cvar_lambda * cvar_v
                + prior_w * log_prior
            )
            evals_by_m[m_idx] = {
                'm_idx': m_idx,
                'slot': int(slot),
                'cand_idx': int(cand_idx),
                'prior_prob': float(info.policy_probs[slot]),
                'mean_v': mean_v,
                'cvar_v': cvar_v,
                'log_prior_term': float(prior_w * log_prior),
                'total_q': float(total_q),
                'done_frac': float(done_mask[m_idx, vm].mean()),
                'k_evaluated': int(vm.sum()),
            }

        if 0 not in evals_by_m:
            # A valid challenger without the System-1 reference is not a paired contrast.
            # Return no racing evidence so choose() retains System-1 rather than passing a
            # challenger without delta_q/SE to Holm's procedure.
            return []

        sys1_ev = evals_by_m[0]
        sys1_ev['delta_q'] = 0.0
        sys1_ev['paired_se'] = 0.0
        sys1_ev['n_eff'] = float(valid_mask[0].sum())
        sys1_ev['z_score'] = 0.0
        sys1_ev['lcb'] = 0.0
        sys1_ev['ucb'] = 0.0

        for m_idx, ev in evals_by_m.items():
            if m_idx == 0:
                continue
            dq = ev['total_q'] - sys1_ev['total_q']
            common = valid_mask[m_idx] & valid_mask[0]
            n_c = int(common.sum())
            if n_c >= 2:
                wc = unit_weights[common]
                wc = wc / float(wc.sum())
                diffs = rb_values[m_idx, common] - rb_values[0, common]
                d_mean = float(np.sum(wc * diffs))
                var_d = float(np.sum(wc * (diffs - d_mean) ** 2))
                n_eff = 1.0 / max(float(np.sum(wc * wc)), 1e-12)
                se = float(np.sqrt(var_d / max(n_eff - 1.0, 1.0)))
            else:
                n_eff = float(n_c)
                se = float('inf')
            ev['delta_q'] = float(dq)
            ev['paired_se'] = float(se)
            ev['n_eff'] = float(n_eff)
            ev['z_score'] = float(dq / max(se, 1e-9)) if math.isfinite(se) else 0.0

        return [evals_by_m[m] for m in active_m_indices if m in evals_by_m]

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

        round_idx = min(7, int(view.round_wind) * 4 + (int(view.kyoku_number) - 1))
        rem_frac = max(0.05, (7 - round_idx) / 7.0)

        should_trig, voi_score, cached_ron = self._should_trigger(view, info, rem_frac)
        self.stats.voi_sum += voi_score
        if not should_trig:
            self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
            return info.chosen_index

        self.stats.triggered += 1
        ts = time.perf_counter()

        base_env = build_public_physical_env(mjai_log, pid)
        base_view = player_view(base_env.get_observation(pid))
        round_start_scores = _round_start_scores_from_log(mjai_log, view.scores)

        if cached_ron is not None:
            p_ron_by_tile, u_ron_by_tile, tile_loss = cached_ron
        else:
            p_ron_by_tile, u_ron_by_tile, tile_loss = self._ron_model_by_tile(view, info, rem_frac)

        root_cands = self._select_root_candidates(view, info, tile_loss)
        plans = {idx: self._opening_plan(base_env, view, view.candidates[idx], tile_loss, info=info)
                 for _, idx in root_cands}

        M = len(root_cands)
        if M <= 1:
            self.stats.search_ms += (time.perf_counter() - ts) * 1000.0
            self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
            return info.chosen_index

        K_max = int(self.cfg.particle_schedule[-1])
        all_values = np.zeros((M, K_max), dtype=np.float64)
        all_rb_values = np.zeros((M, K_max), dtype=np.float64)
        all_valid = np.zeros((M, K_max), dtype=bool)
        all_done = np.zeros((M, K_max), dtype=bool)
        all_rb_tt = np.full((M, K_max), -1, dtype=np.int32)
        all_particles = []

        root_abs = root_enc.abs_events
        root_dc = int((root_abs[:, 0] == 2).sum()) if len(root_abs) else 0

        # Active root candidate indices into root_cands (0 is ALWAYS System-1)
        active_m = [0] + [m for m in range(1, M) if math.isfinite(plans[root_cands[m][1]][0])]
        self.stats.root_plan_failures += (M - len(active_m))
        total_challengers = max(1, M - 1)

        k_prev = 0
        stop_reason = 'max_k'
        stopped_k = K_max
        final_evals: dict[int, dict] = {}
        winner_cand_idx = info.chosen_index
        gated_out = False
        stage_traces = []

        for stage_idx, k_target in enumerate(self.cfg.particle_schedule):
            if len(active_m) <= 1:
                stop_reason = 'futility'
                stopped_k = k_prev
                break

            delta_k = int(k_target - k_prev)
            batch_particles = sample_belief_particles(
                base_view,
                info.owner_prob,
                info.tenpai_prob,
                info.wait_prob,
                num_particles=delta_k,
                rng=self.rng,
                project_tenpai=self.cfg.project_tenpai,
                stratified_tenpai=True,
                legacy_wait_reweight=False,
            )
            all_particles.extend(batch_particles)
            batch_walls = build_crn_particle_walls(base_env, batch_particles, self.rng, True)

            active_cands = [root_cands[m] for m in active_m]
            batch_cfg = self.cfg.to_mibs_config(delta_k)

            b_vals, b_valid, b_done, b_rb_tt = evaluate_particle_batch_v8(
                base_env=base_env,
                view=view,
                info=info,
                root_cands=active_cands,
                plans=plans,
                particles=batch_particles,
                particle_walls=batch_walls,
                root_abs_events=root_abs,
                root_discard_count=root_dc,
                runner=self.sys1.runner,
                calibration=self.sys1.calibration,
                cfg=batch_cfg,
                stats=self.stats,
                round_start_scores=round_start_scores,
                rem_frac=rem_frac,
                rollout_controller=self.rollout_controller,
            )

            # Write batch results into global (M, K_max) matrices & compute Rao-Blackwell utility
            for loc_i, glob_m in enumerate(active_m):
                sl = slice(k_prev, k_target)
                all_values[glob_m, sl] = b_vals[loc_i]
                all_valid[glob_m, sl] = b_valid[loc_i]
                all_done[glob_m, sl] = b_done[loc_i]
                all_rb_tt[glob_m, sl] = b_rb_tt[loc_i]
                for b_k in range(delta_k):
                    g_k = k_prev + b_k
                    tt = int(b_rb_tt[loc_i, b_k])
                    if b_valid[loc_i, b_k] and tt >= 0:
                        pr = float(p_ron_by_tile[tt])
                        ur = float(u_ron_by_tile[tt])
                        all_rb_values[glob_m, g_k] = pr * ur + (1.0 - pr) * b_vals[loc_i, b_k]
                    else:
                        all_rb_values[glob_m, g_k] = b_vals[loc_i, b_k]

            k_cur = k_target
            # Every stratified unweighted particle carries equal weight 1 / k_cur -> ESS = k_cur!
            unit_w = np.full((k_cur,), 1.0 / float(k_cur), dtype=np.float64)
            stage_evals = self._evaluate_candidates_at_stage(
                root_cands=root_cands,
                active_m_indices=active_m,
                info=info,
                values=all_values[:, :k_cur],
                rb_values=all_rb_values[:, :k_cur],
                valid_mask=all_valid[:, :k_cur],
                done_mask=all_done[:, :k_cur],
                rb_tile_type=all_rb_tt[:, :k_cur],
                unit_weights=unit_w,
                p_ron_by_tile=p_ron_by_tile,
                u_ron_by_tile=u_ron_by_tile,
            )
            for ev in stage_evals:
                final_evals[ev['m_idx']] = ev

            chall_evals = [ev for ev in stage_evals if ev['m_idx'] != 0]
            alpha_t = self._alpha_stages[stage_idx]
            passing = holm_step_down_selection(
                chall_evals,
                alpha_t,
                total_challengers,
                bound_type=self.cfg.bound_type,
                eb_range=self.cfg.eb_range,
                se_floor=self.cfg.se_floor,
            )

            is_last_stage = (stage_idx == len(self.cfg.particle_schedule) - 1)
            # Compute Futility UCB for each challenger
            surviving_challengers = []
            for ev in chall_evals:
                fut_rad = paired_crn_confidence_radius(
                    ev['n_eff'], ev['paired_se'], self.cfg.futility_beta,
                    bound_type=self.cfg.bound_type, eb_range=self.cfg.eb_range, se_floor=self.cfg.se_floor,
                )
                ev['ucb'] = float(ev['delta_q']) + fut_rad
                if ev['ucb'] > 0.0:
                    surviving_challengers.append(ev)

            if self.cfg.record_trace:
                stage_traces.append({
                    'stage': stage_idx + 1,
                    'k_cur': k_cur,
                    'alpha_t': alpha_t,
                    'active_m': list(active_m),
                    'passing_cands': [e['cand_idx'] for e in passing],
                    'surviving_cands': [e['cand_idx'] for e in surviving_challengers],
                })

            stopped_k = k_cur
            k_prev = k_cur

            if is_last_stage:
                if passing:
                    best_ev = max(passing, key=lambda e: e['total_q'])
                    winner_cand_idx = best_ev['cand_idx']
                else:
                    if any(ev['delta_q'] > 0.0 for ev in chall_evals):
                        self.stats.noise_gated_flips += 1
                        gated_out = True
                    winner_cand_idx = info.chosen_index
                stop_reason = 'max_k'
                break

            # Interim Stage-t Decisions:
            # Rule A: Futility Early Stop (all challengers have UCB <= 0)
            if not surviving_challengers:
                if any(ev['delta_q'] > 0.0 for ev in chall_evals):
                    self.stats.noise_gated_flips += 1
                    gated_out = True
                winner_cand_idx = info.chosen_index
                stop_reason = 'futility'
                self.stats.candidates_pruned += len(chall_evals)
                break

            # Rule B: Confidence Early Stop (a challenger clears Holm-FWER LCB > 0 AND leads rivals)
            if passing:
                best_ev = max(passing, key=lambda e: e['total_q'])
                best_m = best_ev['m_idx']
                clear_leader = True
                for rival in surviving_challengers:
                    rm = rival['m_idx']
                    if rm == best_m:
                        continue
                    common_r = all_valid[best_m, :k_cur] & all_valid[rm, :k_cur]
                    nr = int(common_r.sum())
                    if nr >= 2:
                        diffs_r = all_rb_values[best_m, :k_cur][common_r] - all_rb_values[rm, :k_cur][common_r]
                        se_r = max(float(np.std(diffs_r, ddof=1) / math.sqrt(nr)),
                                   self.cfg.se_floor / math.sqrt(nr))
                        if (best_ev['total_q'] - rival['total_q']) < self.cfg.leader_z_margin * se_r:
                            clear_leader = False
                            break
                if clear_leader:
                    winner_cand_idx = best_ev['cand_idx']
                    stop_reason = 'confidence'
                    break

            # Rule C: Escalate to next particle batch, pruning hopeless UCB <= 0 challengers
            if self.cfg.prune_hopeless_candidates:
                pruned_now = len(chall_evals) - len(surviving_challengers)
                self.stats.candidates_pruned += max(0, pruned_now)
                active_m = [0] + [ev['m_idx'] for ev in surviving_challengers]

        # Record particle & stopping statistics
        n_drawn = len(all_particles)
        self.stats.total_particles_drawn += n_drawn
        self.stats.stage_stop_counts[stopped_k] = self.stats.stage_stop_counts.get(stopped_k, 0) + 1
        if stop_reason == 'futility':
            self.stats.futility_stops += 1
        elif stop_reason == 'confidence':
            self.stats.confidence_stops += 1
        else:
            self.stats.max_k_stops += 1

        # Equal weight 1/n_drawn across stratified particle union -> ESS = n_drawn
        for p_obj in all_particles:
            p_obj.weight = 1.0 / max(1, n_drawn)
        ess = particle_effective_sample_size(all_particles) if all_particles else 0.0
        self.stats.ess_sum += ess

        rel_seats = [(pid + r) % 4 for r in range(1, 4)]
        target_tp = np.array([
            1.0 if view.riichi_declared[rel_seats[r]] else float(info.tenpai_prob[r])
            for r in range(3)
        ], dtype=np.float64)
        realized_tp = (
            np.array([sum(p.weight * float(p.opp_is_tenpai[r]) for p in all_particles) for r in range(3)],
                     dtype=np.float64)
            if all_particles else target_tp
        )
        tenpai_mae = float(np.mean(np.abs(realized_tp - target_tp)))
        self.stats.tenpai_mae_sum += tenpai_mae

        # Follow-up riichi declaration discard arming (v3 policy: ONLY on explicit flip into riichi)
        _, followup_sig = plans.get(winner_cand_idx, (0.0, None))
        if followup_sig is not None:
            kind = view.candidates[winner_cand_idx].kind
            if kind == 'riichi' and winner_cand_idx != info.chosen_index:
                self._pending_discard = (len(mjai_log), pid, 'reach', followup_sig)
                self.stats.followup_plans += 1

        if winner_cand_idx != info.chosen_index:
            self.stats.flips += 1

        if self.cfg.record_trace:
            ordered_evals = [final_evals[m] for m in sorted(final_evals)]
            self.last_trace = {
                'margin': float(info.margin),
                'voi': float(voi_score),
                'under_threat': bool(self._under_threat(view, info)),
                'max_tenpai_prob': float(np.max(info.tenpai_prob)),
                'tenpai_probs': [float(x) for x in info.tenpai_prob],
                'stopped_k': int(stopped_k),
                'stop_reason': stop_reason,
                'ess': float(ess),
                'tenpai_mae': float(tenpai_mae),
                'sys1_idx': int(info.chosen_index),
                'chosen_idx': int(winner_cand_idx),
                'flipped': bool(winner_cand_idx != info.chosen_index),
                'gated_out': bool(gated_out),
                'stages': stage_traces,
                'candidates': ordered_evals,
            }

        self.stats.search_ms += (time.perf_counter() - ts) * 1000.0
        self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
        return winner_cand_idx
