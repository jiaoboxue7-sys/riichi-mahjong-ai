"""Paired shared-wall Pareto Frontier evaluation for v7 MIBS vs System-1 & Random-Trigger.

Methodological rigor:
  - Evaluates arms using the EXACT same v7 checkpoint, identical wall seeds, and
    four-seat rotation against three Mortal agents.
  - Budget alignment by actual simulated steps (`sim_steps`), calibrated via a
    small pilot estimate of steps-per-trigger so the random-trigger baseline
    maintains a stationary trigger rate while matching MIBS compute budget.
  - Reports end-to-end decision latency quantiles (mean, P50, P90, P95, P99),
    action_match_failure_rate, sim_steps, leaf_evals, and compute ratios.
  - Computes 20,000-draw paired bootstrap 95% confidence intervals clustered by
    shared wall seed (each cluster = all 4 rotated seats on that seed).
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS
from evaluate_external_mortal import summarize
from mortal_bridge import MortalBridge
from play_match import match_result
from v7_mibs import MIBSConfig, V7MIBSAgent


def paired_seed_bootstrap(cand_games, base_games, n_boot=20000, seed=20261209):
    """Paired percentile bootstrap clustered by wall seed (4 seats per cluster)."""
    by_seed_c = {}
    by_seed_b = {}
    for g in cand_games:
        by_seed_c.setdefault(g['seed'], []).append(g)
    for g in base_games:
        by_seed_b.setdefault(g['seed'], []).append(g)
    common_seeds = sorted(set(by_seed_c) & set(by_seed_b))
    S = len(common_seeds)
    if S < 2:
        raise ValueError(f'Need at least 2 shared wall seeds for bootstrap; found {S}')

    # Pre-aggregate per-cluster arrays for vectorized 20,000-draw bootstrap
    c_rank = np.array([sum(g['rank'] for g in by_seed_c[s]) for s in common_seeds], dtype=np.float64)
    b_rank = np.array([sum(g['rank'] for g in by_seed_b[s]) for s in common_seeds], dtype=np.float64)
    c_games = np.array([len(by_seed_c[s]) for s in common_seeds], dtype=np.float64)
    b_games = np.array([len(by_seed_b[s]) for s in common_seeds], dtype=np.float64)

    c_score = np.array([sum(g['score'] for g in by_seed_c[s]) for s in common_seeds], dtype=np.float64)
    b_score = np.array([sum(g['score'] for g in by_seed_b[s]) for s in common_seeds], dtype=np.float64)

    c_wins = np.array([sum(g['wins'] for g in by_seed_c[s]) for s in common_seeds], dtype=np.float64)
    b_wins = np.array([sum(g['wins'] for g in by_seed_b[s]) for s in common_seeds], dtype=np.float64)
    c_di = np.array([sum(g['deal_ins'] for g in by_seed_c[s]) for s in common_seeds], dtype=np.float64)
    b_di = np.array([sum(g['deal_ins'] for g in by_seed_b[s]) for s in common_seeds], dtype=np.float64)
    c_rnds = np.array([sum(g['rounds'] for g in by_seed_c[s]) for s in common_seeds], dtype=np.float64)
    b_rnds = np.array([sum(g['rounds'] for g in by_seed_b[s]) for s in common_seeds], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(n_boot, S))

    def ci_stat(point, draws):
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return {'diff': float(point), 'ci95': [float(lo), float(hi)]}

    d_rank_pt = c_rank.sum() / c_games.sum() - b_rank.sum() / b_games.sum()
    d_rank_dr = c_rank[idx].sum(1) / c_games[idx].sum(1) - b_rank[idx].sum(1) / b_games[idx].sum(1)

    d_score_pt = c_score.sum() / c_games.sum() - b_score.sum() / b_games.sum()
    d_score_dr = c_score[idx].sum(1) / c_games[idx].sum(1) - b_score[idx].sum(1) / b_games[idx].sum(1)

    d_win_pt = c_wins.sum() / c_rnds.sum() - b_wins.sum() / b_rnds.sum()
    d_win_dr = c_wins[idx].sum(1) / c_rnds[idx].sum(1) - b_wins[idx].sum(1) / b_rnds[idx].sum(1)

    d_di_pt = c_di.sum() / c_rnds.sum() - b_di.sum() / b_rnds.sum()
    d_di_dr = c_di[idx].sum(1) / c_rnds[idx].sum(1) - b_di[idx].sum(1) / b_rnds[idx].sum(1)

    return {
        'clusters': S,
        'matches_per_arm': int(c_games.sum()),
        'n_boot': n_boot,
        'mean_rank': ci_stat(d_rank_pt, d_rank_dr),
        'mean_score': ci_stat(d_score_pt, d_score_dr),
        'win_rate_per_round': ci_stat(d_win_pt, d_win_dr),
        'deal_in_rate_per_round': ci_stat(d_di_pt, d_di_dr),
    }


def run_arm(name, checkpoint, cfg, seeds, device):
    agent = V7MIBSAgent(checkpoint, config=cfg, device=device)
    rows = []
    t0 = time.perf_counter()
    for seed_num, seed in enumerate(seeds, start=1):
        for seat in range(4):
            game = MatchAdapter(seed)
            agent.reset_match(seat)
            mortal = {pid: MortalBridge(pid) for pid in range(4) if pid != seat}
            while not game.env.done():
                if game.steps >= 20000:
                    raise RuntimeError('Match exceeded step limit')
                views = game.views()
                choices = {
                    pid: (agent.choose(view, game.env.mjai_log)
                          if pid == seat
                          else mortal[pid].choose(view, game.env.mjai_log))
                    for pid, view in views.items()
                }
                game.step(choices)
            res = match_result(game)
            rows.append(dict(
                seed=seed, seat=seat, rank=res['ranks'][seat],
                score=res['scores'][seat], rounds=res['rounds'],
                wins=res['wins'][seat], deal_ins=res['deal_in_rounds'][seat],
            ))
        print(f'[{name}] completed wall seed {seed_num}/{len(seeds)} ({seed})', flush=True)
    dt = time.perf_counter() - t0
    st = agent.stats
    lats = np.asarray(st.decision_latencies_ms, dtype=np.float64)
    p50, p90, p95, p99 = (np.percentile(lats, [50, 90, 95, 99]).tolist()
                          if len(lats) else [0.0, 0.0, 0.0, 0.0])

    summary = summarize(rows)
    summary.update({
        'arm': name,
        'elapsed_sec': round(dt, 2),
        'sec_per_match': round(dt / max(1, len(rows)), 3),
        'total_decisions': st.total_decisions,
        'multi_option_decisions': st.multi_option_decisions,
        'triggered': st.triggered,
        'trigger_rate': st.triggered / max(1, st.multi_option_decisions),
        'flips': st.flips,
        'noise_gated_flips': st.noise_gated_flips,
        'root_plan_failures': st.root_plan_failures,
        'followup_plans': st.followup_plans,
        'followup_discards': st.followup_discards,
        'flip_rate_of_triggered': st.flips / max(1, st.triggered),
        'mean_ess': st.ess_sum / max(1, st.triggered),
        'mean_tenpai_mae': st.tenpai_mae_sum / max(1, st.triggered),
        'sim_steps': st.sim_steps,
        'sim_steps_per_decision': st.sim_steps / max(1, st.total_decisions),
        'sim_steps_per_trigger': st.sim_steps / max(1, st.triggered),
        'leaf_evals': st.leaf_evals,
        'action_match_attempts': st.action_match_attempts,
        'action_match_failures': st.action_match_failures,
        'action_match_failure_rate': st.action_match_failures / max(1, st.action_match_attempts),
        'latency_ms': {
            'mean': float(lats.mean()) if len(lats) else 0.0,
            'p50': float(p50),
            'p90': float(p90),
            'p95': float(p95),
            'p99': float(p99),
        },
        'mean_sys1_ms': st.system1_ms / max(1, st.total_decisions),
        'search_ms_total': st.search_ms,
        'mean_search_ms_per_trigger': st.search_ms / max(1, st.triggered),
    })
    print(
        f"[{name}] rank={summary['mean_rank']:.3f} score={summary['mean_score']:.0f} "
        f"win={summary['win_rate_per_round']:.1%} dealin={summary['deal_in_rate_per_round']:.1%} "
        f"trig={summary['trigger_rate']:.1%} flips={st.flips}(gated={st.noise_gated_flips}) "
        f"ESS={summary['mean_ess']:.1f} sim_steps={st.sim_steps} fail_rate={summary['action_match_failure_rate']:.3%} "
        f"lat(mean/p50/p95)={summary['latency_ms']['mean']:.2f}/{p50:.2f}/{p95:.2f}ms",
        flush=True,
    )
    return {'config': asdict(cfg), 'summary': summary, 'games': rows}


def calibrate_random_rate_by_sim_steps(checkpoint, mibs_summary, base_cfg, calib_seeds, device):
    """Estimate random-trigger sim_steps/trigger on disjoint calibration seeds so the
    random-trigger baseline matches MIBS actual sim_steps budget (not just trigger rate)."""
    if not mibs_summary['sim_steps']:
        return 0.0
    probe_rate = max(0.05, min(0.5, float(mibs_summary['trigger_rate'])))
    probe_cfg = replace(base_cfg, mode='random', random_rate=probe_rate, seed=base_cfg.seed + 777)
    probe = run_arm('random_calib_probe', checkpoint, probe_cfg, calib_seeds, device)['summary']
    rand_steps_per_trig = probe['sim_steps_per_trigger']
    target_steps_per_multi = mibs_summary['sim_steps'] / max(1, mibs_summary['multi_option_decisions'])
    if rand_steps_per_trig > 0:
        calibrated = float(np.clip(target_steps_per_multi / rand_steps_per_trig, 0.005, 1.0))
    else:
        calibrated = float(mibs_summary['trigger_rate'])
    print(
        f"[budget_calib] mibs_steps/multi={target_steps_per_multi:.2f} "
        f"rand_steps/trig={rand_steps_per_trig:.1f} -> calibrated_random_rate={calibrated:.4f}",
        flush=True,
    )
    return calibrated


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, default=8)
    p.add_argument('--seed-base', type=int, default=800000000,
                   help='Held-out seed base (disjoint from 720000000 dev/audit seeds)')
    p.add_argument('--version', choices=('v1', 'v2', 'v3'), default='v3')
    p.add_argument('--particles', type=int)
    p.add_argument('--rollout-plies', type=int, default=12)
    p.add_argument('--tau-margin', type=float)
    p.add_argument('--tau-margin-threat', type=float)
    p.add_argument('--prior-weight', type=float)
    p.add_argument('--flip-z', type=float)
    p.add_argument('--risk-weight', type=float)
    p.add_argument('--with-always', action='store_true', help='Also evaluate full-search mode=always ceiling')
    p.add_argument('--tau-sweep', type=str, default=None,
                   help='Optional comma-separated tau_margin sweep (e.g. 0.15,0.35,0.65) for multi-point Pareto curve')
    p.add_argument('--with-v1', action='store_true', help='Rerun the historical 8-particle MIBS arm')
    p.add_argument('--calib-seeds', type=int, default=2, help='Disjoint seeds to align random sim_steps budget')
    p.add_argument('--n-boot', type=int, default=20000)
    p.add_argument('--device', type=str, default=None)
    args = p.parse_args()
    if args.seeds < 2 or args.calib_seeds < 1:
        p.error('Use at least two evaluation seeds and one calibration seed')

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    seeds = [args.seed_base + i * 104729 for i in range(args.seeds)]
    calib_seeds = [args.seed_base + (args.seeds + 100 + i) * 104729 for i in range(args.calib_seeds)]

    results = {}
    # 1. Pure System-1 baseline
    results['sys1'] = run_arm(
        'sys1', args.checkpoint,
        MIBSConfig(mode='never'),
        seeds, args.device,
    )
    # 2. Margin-Triggered Belief Search (MIBS)
    v1_cfg = MIBSConfig(search_version='v1', tau_margin=1.0, tau_margin_threat=2.50,
                        num_particles=8, risk_weight=0.40, prior_weight=0.35, use_calibration=False)
    v2_cfg = MIBSConfig(search_version='v2', tau_margin=0.35, tau_margin_threat=0.60,
                        num_particles=16, risk_weight=1.0, prior_weight=0.35, use_calibration=False)
    base_by_ver = {'v1': v1_cfg, 'v2': v2_cfg, 'v3': MIBSConfig(search_version='v3')}
    mibs_cfg = base_by_ver[args.version]
    overrides = {
        'tau_margin': args.tau_margin,
        'tau_margin_threat': args.tau_margin_threat,
        'num_particles': args.particles,
        'prior_weight': args.prior_weight,
        'flip_z_threshold': args.flip_z,
        'risk_weight': args.risk_weight,
    }
    mibs_cfg = replace(mibs_cfg, rollout_plies=args.rollout_plies,
                       **{k: v for k, v in overrides.items() if v is not None})
    results['mibs'] = run_arm('mibs', args.checkpoint, mibs_cfg, seeds, args.device)

    # 3. Budget-aligned Random-Trigger ablation (aligned by actual sim_steps)
    cal_rate = calibrate_random_rate_by_sim_steps(
        args.checkpoint, results['mibs']['summary'], mibs_cfg, calib_seeds, args.device
    )
    results['random_budget_matched'] = run_arm(
        'random_budget_matched', args.checkpoint,
        replace(mibs_cfg, mode='random', random_rate=cal_rate),
        seeds, args.device,
    )
    if args.with_always:
        results['always'] = run_arm(
            'always', args.checkpoint,
            replace(mibs_cfg, mode='always'),
            seeds, args.device,
        )
    if args.tau_sweep:
        for raw_tau in args.tau_sweep.split(','):
            tau_val = float(raw_tau.strip())
            tau_th = max(tau_val, round(tau_val * 1.7, 3))
            arm_key = f'mibs_tau_{tau_val:.2f}'
            sweep_cfg = replace(mibs_cfg, tau_margin=tau_val, tau_margin_threat=tau_th)
            results[arm_key] = run_arm(arm_key, args.checkpoint, sweep_cfg, seeds, args.device)
    if args.with_v1:
        results['mibs_v1'] = run_arm('mibs_v1', args.checkpoint, v1_cfg, seeds, args.device)

    mibs_s = results['mibs']['summary']
    rand_s = results['random_budget_matched']['summary']
    budget_audit = {
        'calibrated_random_rate': cal_rate,
        'mibs_sim_steps': mibs_s['sim_steps'],
        'random_sim_steps': rand_s['sim_steps'],
        'sim_steps_ratio_rand_over_mibs': rand_s['sim_steps'] / max(1, mibs_s['sim_steps']),
        'search_ms_ratio_rand_over_mibs': rand_s['search_ms_total'] / max(1e-6, mibs_s['search_ms_total']),
        'leaf_evals_ratio_rand_over_mibs': rand_s['leaf_evals'] / max(1, mibs_s['leaf_evals']),
    }

    contrasts = {
        'mibs_minus_sys1': paired_seed_bootstrap(
            results['mibs']['games'], results['sys1']['games'], n_boot=args.n_boot
        ),
        'mibs_minus_random': paired_seed_bootstrap(
            results['mibs']['games'], results['random_budget_matched']['games'], n_boot=args.n_boot
        ),
        'random_minus_sys1': paired_seed_bootstrap(
            results['random_budget_matched']['games'], results['sys1']['games'], n_boot=args.n_boot
        ),
    }
    if args.with_always:
        contrasts['always_minus_sys1'] = paired_seed_bootstrap(
            results['always']['games'], results['sys1']['games'], n_boot=args.n_boot
        )
        contrasts['mibs_minus_always'] = paired_seed_bootstrap(
            results['mibs']['games'], results['always']['games'], n_boot=args.n_boot
        )
    if args.with_v1:
        contrasts['mibs_minus_v1'] = paired_seed_bootstrap(
            results['mibs']['games'], results['mibs_v1']['games'], n_boot=args.n_boot
        )

    report = {
        'checkpoint': str(args.checkpoint.resolve()),
        'engine': ENGINE_VERSION,
        'rules': RULE_FLAGS,
        'seeds': seeds,
        'calibration_seeds': calib_seeds,
        'device': args.device or ('cuda' if torch.cuda.is_available() else 'cpu'),
        'budget_audit': budget_audit,
        'contrasts': contrasts,
        'arms': results,
    }
    (args.output / 'pareto_report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print('BUDGET AUDIT:', json.dumps(budget_audit, indent=2), flush=True)
    print('PAIRED CONTRASTS:', json.dumps(contrasts, indent=2), flush=True)
    print('Saved:', args.output / 'pareto_report.json', flush=True)


if __name__ == '__main__':
    main()
