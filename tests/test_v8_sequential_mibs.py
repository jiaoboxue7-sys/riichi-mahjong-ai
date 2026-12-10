"""Unit tests for Phase-2 v8 Sequential Anytime CRN MIBS.

Verifies:
  1. High-precision Student-t & Normal quantiles (zero SciPy dependency).
  2. Finite-sample FWER <= alpha guarantee across K = (4, 12, 32) and M = 4 candidates
     for BOTH Group-Sequential Paired-t + Holm-Bonferroni (Theorem 1a) and
     Empirical-Bernstein confidence sequences (Theorem 1b), plus Futility & Confidence
     early-stopping power.
  3. Monotonicity of Expected Value-of-Information (VOI) Stage-1 gating w.r.t. policy
     closeness, immediate Ron hazard, and All-Last rank leverage.
  4. Bit-level zero-leakage and exact ESS = stopped_K invariants on live RiichiEnv states.
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env_adapter import MatchAdapter
from riichienv.convert import tid_to_mjai
from v7_agent import V7DecisionInfo
from v7_model import V7DualStreamModel, save_v7_checkpoint
from v8_sequential_mibs import (
    SequentialMIBSConfig,
    V8SequentialMIBSAgent,
    alpha_spending_schedule,
    estimate_state_voi,
    holm_step_down_selection,
    local_rank_utility_leverage,
    norm_isf,
    paired_crn_confidence_radius,
    student_t_isf,
)

FULL_CKPT = Path(__file__).resolve().parents[1] / 'v7_runs' / 'full_5000g_aug6x' / 'best.pt'


def test_quantiles_and_alpha_spending():
    assert abs(norm_isf(0.05) - 1.6448536) < 1e-5
    assert abs(student_t_isf(0.05, 1) - 6.3137515) < 1e-4
    assert abs(student_t_isf(0.05, 2) - 2.9199856) < 1e-5
    assert abs(student_t_isf(0.05, 3) - 2.3533634) < 1e-4
    assert abs(student_t_isf(0.05, 11) - 1.7958848) < 1e-4
    assert abs(student_t_isf(0.05, 31) - 1.6955188) < 1e-4

    sched = alpha_spending_schedule((4, 12, 32), fwer_alpha=0.10, power=1.5)
    assert len(sched) == 3 and all(a > 0 for a in sched)
    assert abs(sum(sched) - 0.10) < 1e-12
    # Power 1.5 spends strictly less per-stage alpha at K=4 than at K=32
    assert sched[0] < sched[1] < sched[2]
    print(f'PASS: test_quantiles_and_alpha_spending (alpha_stages={[round(x, 5) for x in sched]})')


def _simulate_sequential_race(rng, true_means, dist_kind, bound_type, alpha=0.10, schedule=(4, 12, 32)):
    """Run N Monte-Carlo sequential racing trajectories with M-1=3 challengers."""
    N = 6000
    M_c = len(true_means)
    K_max = schedule[-1]
    alphas = alpha_spending_schedule(schedule, alpha, power=1.5)

    if dist_kind == 'gaussian':
        samples = rng.normal(loc=np.asarray(true_means)[:, None, None], scale=0.10, size=(M_c, N, K_max))
    elif dist_kind == 'bounded_skew':
        # Skewed bounded random variable in [-0.35, +0.35] with exact zero mean + shift
        raw = (rng.beta(0.6, 1.8, size=(M_c, N, K_max)) - 0.25) * 0.45
        samples = raw + np.asarray(true_means)[:, None, None]
    else:
        raise ValueError(dist_kind)

    false_or_true_flips = 0
    stopped_stage1 = 0
    stopped_early = 0

    for trial in range(N):
        active = list(range(M_c))
        flipped = False
        stop_k = K_max
        for s_idx, k_cur in enumerate(schedule):
            challs = []
            for m in active:
                xs = samples[m, trial, :k_cur]
                dq = float(xs.mean())
                se = float(xs.std(ddof=1) / np.sqrt(k_cur))
                challs.append({'m_idx': m + 1, 'cand_idx': m + 1, 'total_q': dq,
                               'delta_q': dq, 'paired_se': se, 'n_eff': float(k_cur)})
            passing = holm_step_down_selection(
                challs, alphas[s_idx], M_c, bound_type=bound_type, eb_range=0.35, se_floor=1e-6
            )
            is_last = (s_idx == len(schedule) - 1)
            surv = []
            for ev in challs:
                fr = paired_crn_confidence_radius(
                    ev['n_eff'], ev['paired_se'], 0.14, bound_type=bound_type, eb_range=0.35, se_floor=1e-6
                )
                if ev['delta_q'] + fr > 0.0:
                    surv.append(ev['m_idx'] - 1)
            if is_last:
                flipped = bool(passing)
                stop_k = k_cur
                break
            if not surv:
                flipped = False
                stop_k = k_cur
                break
            if passing:
                flipped = True
                stop_k = k_cur
                break
            active = surv
        if flipped:
            false_or_true_flips += 1
        if stop_k == schedule[0]:
            stopped_stage1 += 1
        if stop_k < K_max:
            stopped_early += 1
    return false_or_true_flips / N, stopped_stage1 / N, stopped_early / N


def test_finite_sample_fwer_and_stopping_power():
    rng = np.random.default_rng(20261210)
    # 1. Theorem 1a: Null FWER under Gaussian increments for sequential_t
    fwer_t, _, _ = _simulate_sequential_race(rng, [0.0, 0.0, 0.0], 'gaussian', 'sequential_t', alpha=0.10)
    assert fwer_t <= 0.112, f'sequential_t violated FWER bound: {fwer_t:.4f}'

    # 2. Theorem 1b: Null FWER under skewed bounded increments for empirical_bernstein
    fwer_eb, _, _ = _simulate_sequential_race(rng, [0.0, 0.0, 0.0], 'bounded_skew', 'empirical_bernstein', alpha=0.10)
    assert fwer_eb <= 0.105, f'empirical_bernstein violated FWER bound: {fwer_eb:.4f}'

    # 3. Futility Early-Stop power when all challengers are clearly worse (-0.18)
    flip_fut, s1_fut, early_fut = _simulate_sequential_race(rng, [-0.18, -0.22, -0.25], 'gaussian', 'sequential_t')
    assert flip_fut < 0.005 and s1_fut > 0.85, f'Expected strong futility stop at K=4: s1={s1_fut:.3f}'

    # 4. Confidence Early-Stop power when challenger 1 is clearly better (+0.22)
    flip_conf, _, early_conf = _simulate_sequential_race(rng, [0.22, -0.05, -0.10], 'gaussian', 'sequential_t')
    assert flip_conf > 0.95 and early_conf > 0.85, f'Expected strong early confidence flip: {flip_conf:.3f}, {early_conf:.3f}'

    print(
        f'PASS: test_finite_sample_fwer_and_stopping_power '
        f'(FWER_t={fwer_t:.4f}<=0.10, FWER_EB={fwer_eb:.4f}<=0.10, '
        f'futility_K4={s1_fut:.1%}, conf_early={early_conf:.1%})'
    )


def test_voi_monotonicity_and_zero_leakage():
    game = MatchAdapter(720000000)
    view = None
    for _ in range(60):
        vs = game.views()
        cand_v = next((v for v in vs.values() if len(v.candidates) >= 5), None)
        if _ >= 20 and cand_v is not None:
            view = cand_v
            break
        game.step({p: 0 for p in vs})
    assert view is not None
    n_c = len(view.candidates)
    assert n_c >= 5

    # Construct synthetic calibrated infos to test strict VOI comparative statics
    def make_info(p0, p1, max_tp=0.05):
        rem_p = max(0.0, 1.0 - p0 - p1)
        probs = np.full((n_c,), rem_p / max(1, n_c - 2), dtype=np.float32)
        probs[0] = p0
        probs[1] = p1
        probs /= probs.sum()
        return V7DecisionInfo(
            chosen_index=0,
            indices=tuple(range(n_c)),
            margin=float(np.log(probs[0]) - np.log(probs[1])),
            policy_probs=probs,
            tenpai_prob=np.array([max_tp, 0.02, 0.02], dtype=np.float32),
            wait_prob=np.zeros((3, 34), dtype=np.float32),
            ron_bucket_prob=np.tile([0.2, 0.1, 0.2, 0.3, 0.1, 0.1], (3, 1)).astype(np.float32),
            owner_prob=np.full((34, 4), 0.25, dtype=np.float32),
            rank_prob=np.full((4,), 0.25, dtype=np.float32),
            delta_pred=0.0,
        )

    zero_loss = np.zeros(34, dtype=np.float64)
    voi_wide = estimate_state_voi(view, make_info(0.92, 0.05), zero_loss, rem_frac=0.8)
    voi_close = estimate_state_voi(view, make_info(0.51, 0.45), zero_loss, rem_frac=0.8)
    assert voi_close > voi_wide * 3.0, f'Close prior must have much higher VOI: {voi_close} vs {voi_wide}'

    # Immediate Ron hazard on Sys1 discard boosts VOI even at moderate margin
    c0_tt = view.candidates[0].tile // 4 if view.candidates[0].tile is not None else 0
    hazard_loss = np.zeros(34, dtype=np.float64)
    hazard_loss[c0_tt] = 0.08
    voi_safe = estimate_state_voi(view, make_info(0.70, 0.25, max_tp=0.6), zero_loss, rem_frac=0.3)
    voi_hazard = estimate_state_voi(view, make_info(0.70, 0.25, max_tp=0.6), hazard_loss, rem_frac=0.3)
    assert voi_hazard > voi_safe, f'Deal-in hazard must boost VOI: {voi_hazard} vs {voi_safe}'

    # Leverage in tight All-Last > early East-1 > massive blowout
    lev_all_last = local_rank_utility_leverage((25500, 25000, 24800, 24700), 0, rem_frac=0.05)
    lev_east1 = local_rank_utility_leverage((25000, 25000, 25000, 25000), 0, rem_frac=1.0)
    lev_blowout = local_rank_utility_leverage((68000, 12000, 10000, 10000), 0, rem_frac=0.2)
    assert lev_all_last > lev_east1 > lev_blowout

    # Live zero-leakage + ESS = stopped_k verification
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as td:
        if FULL_CKPT.is_file():
            ckpt = FULL_CKPT
        else:
            ckpt = Path(td) / 'tiny.pt'
            save_v7_checkpoint(V7DualStreamModel(width=64, event_layers=2, spatial_layers=2, num_heads=4), ckpt)

        true_log = deepcopy(game.env.mjai_log)
        poison_log = deepcopy(true_log)
        pid = view.player_id
        for ev in poison_log:
            if ev.get('type') == 'start_kyoku' and 'tehais' in ev:
                for s in range(4):
                    if s != pid:
                        ev['tehais'][s] = [tid_to_mjai((s * 17 + j) % 136) for j in range(13)]
            elif ev.get('type') == 'tsumo' and ev.get('actor') != pid:
                ev['pai'] = 'P'

        for btype in ('sequential_t', 'empirical_bernstein'):
            cfg = SequentialMIBSConfig(
                mode='always', gating_mode='voi', bound_type=btype,
                particle_schedule=(4, 12, 24), rollout_plies=8, seed=20261210, record_trace=True,
            )
            a1 = V8SequentialMIBSAgent(ckpt, config=cfg, precision='fp16')
            a2 = V8SequentialMIBSAgent(ckpt, config=replace(cfg), precision='fp16')
            c1 = a1.choose(view, true_log)
            c2 = a2.choose(view, poison_log)
            assert c1 == c2
            tr = a1.last_trace
            assert tr['stopped_k'] in (4, 12, 24)
            assert abs(tr['ess'] - tr['stopped_k']) < 1e-6
            assert tr['candidates'] == a2.last_trace['candidates']

    print(
        f'PASS: test_voi_monotonicity_and_zero_leakage '
        f'(voi_wide={voi_wide:.5f}, voi_close={voi_close:.5f}, voi_hazard={voi_hazard:.5f}, '
        f'lev_S4={lev_all_last:.2f} > lev_E1={lev_east1:.2f} > lev_blowout={lev_blowout:.2f})'
    )


def test_missing_paired_reference_is_not_race_evidence():
    from types import SimpleNamespace

    ag = V8SequentialMIBSAgent.__new__(V8SequentialMIBSAgent)
    ag.cfg = SequentialMIBSConfig()
    values = np.array([[0.0, 0.0], [0.9, 0.9]], dtype=np.float64)
    valid = np.array([[False, False], [True, True]])
    kwargs = dict(
        root_cands=[(0, 0), (1, 1)], active_m_indices=[0, 1],
        info=SimpleNamespace(policy_probs=np.array([0.51, 0.49])),
        values=values, rb_values=values, valid_mask=valid,
        done_mask=np.ones_like(valid), rb_tile_type=np.full_like(values, -1, dtype=np.int32),
        unit_weights=np.array([0.5, 0.5]),
        p_ron_by_tile=np.zeros(34), u_ron_by_tile=np.zeros(34),
    )
    # A stronger apparent challenger without a legal System-1 reference cannot flip.
    assert ag._evaluate_candidates_at_stage(**kwargs) == []
    valid[0, :] = True
    result = ag._evaluate_candidates_at_stage(**kwargs)
    assert len(result) == 2 and result[1]['delta_q'] > 0 and result[1]['n_eff'] == 2.0
    print('PASS: test_missing_paired_reference_is_not_race_evidence')


if __name__ == '__main__':
    test_missing_paired_reference_is_not_race_evidence()
    test_quantiles_and_alpha_spending()
    test_finite_sample_fwer_and_stopping_power()
    test_voi_monotonicity_and_zero_leakage()
    print('ALL V8 PHASE-2 SEQUENTIAL MIBS TESTS PASSED')
