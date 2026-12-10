"""Decision-level paired counterfactual evaluation for v7 MIBS on held-out seeds.

Directly addresses the two foundational methodological questions with ~20x-50x
lower variance than whole-match rank:
  1. Does search itself improve decisions (`always` vs `System-1`)?
  2. Does margin + belief-threat gating (`MIBS(tau)`) outperform `sim_steps`-matched
     random triggering across a multi-point compute Pareto frontier?

Strict Zero-Leakage Protocol:
  - The evaluated V7MIBSAgent receives ONLY `DecisionView` and public `mjai_log`
    (verified zero-leakage).
  - Offline counterfactual evaluation ONLY accesses `game.env` AFTER the agent has
    committed to `sys1_idx` and `search_idx`: it clones the true mid-kyoku physical
    state (true 4 concealed hands + true 14-tile dead wall) and runs `R` paired CRN
    live-wall completions to the end of the kyoku against 3x real `MortalBridge`
    opponents (with `System-1` continuation for subsequent self turns).
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from analyze_v7_mibs_flips import _check_immediate_ron, _format_cand
from env_adapter import Candidate, ENGINE_VERSION, MatchAdapter, RULE_FLAGS, player_view
from mortal_bridge import MortalBridge
from v7_mibs import MIBSConfig, V7MIBSAgent, _match_candidate_in_legal, _scores_to_rank_utility


def _play_counterfactual_kyoku(base_game_env, seat, root_cand, followup_sig, sys1_agent, live_wall_perm=None):
    """Clone true mid-kyoku env, optionally permute remaining live wall (preserving
    the 14-tile dead wall env.wall[:14] and all true concealed hands), execute
    `root_cand` for `seat`, and play to `end_kyoku` against 3x MortalBridge."""
    env = base_game_env.clone()
    if live_wall_perm is not None:
        cur_wall = list(env.wall)
        if len(cur_wall) > 14:
            env.wall = cur_wall[:14] + list(live_wall_perm)

    round_idx = min(7, int(env.round_wind) * 4 + int(getattr(env.get_observation(seat), 'kyoku_index', 0)))
    rem_frac = max(0.05, (7 - round_idx) / 7.0)

    # Fresh MortalBridge instances replay mjai_log up to the branch point cleanly
    mortal = {pid: MortalBridge(pid) for pid in range(4) if pid != seat}

    obs_map = {pid: ob for pid, ob in env.get_observations().items() if ob.legal_actions()}
    if seat not in obs_map:
        raise RuntimeError(f'Seat {seat} not active at counterfactual branch point')

    matched_root = _match_candidate_in_legal(root_cand, obs_map[seat].legal_actions())
    if matched_root is None:
        raise RuntimeError(f'Failed to match root candidate {root_cand} in true env clone')

    root_actions = {}
    for pid, ob in obs_map.items():
        if pid == seat:
            root_actions[pid] = matched_root
        else:
            v = player_view(ob)
            idx = mortal[pid].choose(v, env.mjai_log)
            act = _match_candidate_in_legal(v.candidates[idx], ob.legal_actions())
            root_actions[pid] = act if act is not None else ob.legal_actions()[0]

    before_log = len(env.mjai_log)
    env.step(root_actions)
    kyoku_ended = any(e.get('type') == 'end_kyoku' for e in env.mjai_log[before_log:])
    pending_sig = followup_sig if (root_cand.kind == 'riichi' and followup_sig is not None) else None

    guard = 0
    while not kyoku_ended and not env.done():
        guard += 1
        if guard > 400:
            raise RuntimeError('Counterfactual kyoku exceeded 400 steps')
        obs_map = {pid: ob for pid, ob in env.get_observations().items() if ob.legal_actions()}
        if not obs_map:
            break
        step_actions = {}
        for pid, ob in obs_map.items():
            v = player_view(ob)
            if pid == seat:
                chosen_idx = None
                if pending_sig is not None:
                    for idx, c in enumerate(v.candidates):
                        if c.kind == 'discard' and c.tile is not None and (c.tile // 4, c.tile in (16, 52, 88)) == pending_sig:
                            chosen_idx = idx
                            break
                    pending_sig = None
                if chosen_idx is None:
                    chosen_idx = sys1_agent.choose(v, env.mjai_log)
            else:
                chosen_idx = mortal[pid].choose(v, env.mjai_log)
            act = _match_candidate_in_legal(v.candidates[chosen_idx], ob.legal_actions())
            step_actions[pid] = act if act is not None else ob.legal_actions()[0]

        pos = len(env.mjai_log)
        env.step(step_actions)
        if any(e.get('type') == 'end_kyoku' for e in env.mjai_log[pos:]):
            kyoku_ended = True

    end_scores = [int(s) for s in env.scores()]
    end_util = float(_scores_to_rank_utility(end_scores, seat, rem_frac))
    return end_scores[seat], end_util


def _paired_bootstrap_ci(values, clusters=None, n_boot=20000, seed=20261209):
    """Compute point mean, paired SE, and 95% bootstrap CI (decision-level and cluster-level)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {'n': 0, 'mean': 0.0, 'sum': 0.0, 'se': 0.0, 'ci95': [0.0, 0.0]}
    mean_pt = float(arr.mean())
    sum_pt = float(arr.sum())
    se_pt = float(arr.std(ddof=1) / np.sqrt(n)) if n >= 2 else 0.0
    rng = np.random.default_rng(seed)
    if n >= 2:
        idx = rng.integers(0, n, size=(n_boot, n))
        draws = arr[idx].mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
    else:
        lo, hi = mean_pt, mean_pt
    out = {
        'n': int(n),
        'mean': mean_pt,
        'sum': sum_pt,
        'se': se_pt,
        't_stat': float(mean_pt / se_pt) if se_pt > 1e-12 else 0.0,
        'ci95': [float(lo), float(hi)],
    }
    if clusters is not None:
        uniq = sorted(set(clusters))
        if len(uniq) >= 2:
            c_sums = np.array([arr[np.asarray(clusters) == c].sum() for c in uniq], dtype=np.float64)
            c_cnts = np.array([np.sum(np.asarray(clusters) == c) for c in uniq], dtype=np.float64)
            cidx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
            cdraws = c_sums[cidx].sum(axis=1) / np.maximum(c_cnts[cidx].sum(axis=1), 1.0)
            clo, chi = np.percentile(cdraws, [2.5, 97.5])
            out['cluster_ci95'] = [float(clo), float(chi)]
            out['clusters'] = len(uniq)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/pilot_500g/best.pt'))
    p.add_argument('--output', type=Path, default=Path('v7_runs/counterfactual_v3_heldout'))
    p.add_argument('--seeds', type=int, default=4, help='Number of fresh shared wall seeds (x4 seats)')
    p.add_argument('--seed-base', type=int, default=800000000,
                   help='Held-out seed base (strictly disjoint from 720000000 dev seeds)')
    p.add_argument('--version', choices=('v1', 'v2', 'v3'), default='v3')
    p.add_argument('--particles', type=int, default=16)
    p.add_argument('--rollout-plies', type=int, default=12)
    p.add_argument('--flip-z', type=float, default=1.25)
    p.add_argument('--prior-weight', type=float, default=None)
    p.add_argument('--cf-rollouts', type=int, default=12,
                   help='Number of paired CRN live-wall completions per flip (r=0 is exact true wall)')
    p.add_argument('--tau-grid', type=str, default='0.15,0.25,0.35,0.50,0.75,1.00',
                   help='Comma-separated tau_margin grid for selective Pareto curve')
    p.add_argument('--resume', action='store_true',
                   help='Resume from output/cf_progress.json if present')
    p.add_argument('--device', type=str, default=None)
    args = p.parse_args()

    if args.seed_base == 720000000:
        print('WARNING: seed_base=720000000 was used for v1/v2 development; use >=800000000 for confirmatory eval!', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    cfg = MIBSConfig(
        mode='always',
        search_version=args.version,
        num_particles=args.particles,
        rollout_plies=args.rollout_plies,
        flip_z_threshold=args.flip_z,
        prior_weight=args.prior_weight,
        use_calibration=(args.version == 'v3'),
        record_trace=True,
    )
    agent = V7MIBSAgent(args.checkpoint, config=cfg, device=args.device)
    cf_rng = np.random.default_rng(20261210)
    seeds = [args.seed_base + i * 104729 for i in range(args.seeds)]
    tau_values = [float(x.strip()) for x in args.tau_grid.split(',') if x.strip()]

    t_start = time.perf_counter()
    decisions = []
    flip_records = []
    done_seeds = set()
    prog_file = args.output / 'cf_progress.json'
    if args.resume and prog_file.is_file():
        saved = json.loads(prog_file.read_text(encoding='utf8'))
        decisions = saved.get('decisions', [])
        flip_records = saved.get('flips', [])
        done_seeds = set(saved.get('done_seeds', []))
        print(
            f"[RESUME] Loaded {len(done_seeds)} completed seeds "
            f"({len(decisions)} decisions, {len(flip_records)} flips) from {prog_file}",
            flush=True,
        )

    for s_idx, seed in enumerate(seeds, start=1):
        if seed in done_seeds:
            continue
        for seat in range(4):
            game = MatchAdapter(seed)
            agent.reset_match(seat)
            mortal = {pid: MortalBridge(pid) for pid in range(4) if pid != seat}
            while not game.env.done():
                if game.steps >= 20000:
                    raise RuntimeError('Match exceeded step limit')
                views = game.views()
                choices = {}
                for pid, v in views.items():
                    if pid != seat:
                        choices[pid] = mortal[pid].choose(v, game.env.mjai_log)
                        continue

                    if len(v.candidates) <= 1:
                        choices[pid] = 0
                        continue

                    prev_steps = agent.stats.sim_steps
                    prev_ms = agent.stats.search_ms
                    search_idx = agent.choose(v, game.env.mjai_log)
                    # Clear any armed pending discard because reference trajectory follows System-1
                    pending = agent._pending_discard
                    agent._pending_discard = None

                    tr = agent.last_trace
                    sys1_idx = tr['sys1_idx']
                    step_cost = agent.stats.sim_steps - prev_steps
                    ms_cost = agent.stats.search_ms - prev_ms

                    delta_pts_true = 0.0
                    delta_pts_cf = 0.0
                    delta_u_true = 0.0
                    delta_u_cf = 0.0

                    if search_idx != sys1_idx:
                        s1_cand = v.candidates[sys1_idx]
                        mb_cand = v.candidates[search_idx]
                        followup_sig = pending[3] if pending is not None else None

                        s1_imm_ron, s1_imm_loss, _ = _check_immediate_ron(game.env, seat, s1_cand)
                        mb_imm_ron, mb_imm_loss, _ = _check_immediate_ron(game.env, seat, mb_cand)

                        true_wall = list(game.env.wall)
                        live_tail = true_wall[14:] if len(true_wall) > 14 else []

                        pts_diffs = []
                        u_diffs = []
                        for r_idx in range(args.cf_rollouts):
                            if r_idx == 0 or len(live_tail) <= 1:
                                perm = None
                            else:
                                perm = list(live_tail)
                                cf_rng.shuffle(perm)
                            sc_s1, u_s1 = _play_counterfactual_kyoku(
                                game.env, seat, s1_cand, None, agent.sys1, live_wall_perm=perm
                            )
                            sc_mb, u_mb = _play_counterfactual_kyoku(
                                game.env, seat, mb_cand, followup_sig, agent.sys1, live_wall_perm=perm
                            )
                            pts_diffs.append(float(sc_mb - sc_s1))
                            u_diffs.append(float(u_mb - u_s1))

                        delta_pts_true = pts_diffs[0]
                        delta_u_true = u_diffs[0]
                        delta_pts_cf = float(np.mean(pts_diffs))
                        delta_u_cf = float(np.mean(u_diffs))

                        flip_rec = {
                            'seed': seed,
                            'seat': seat,
                            'round': f"{'ESWN'[v.round_wind]}{v.kyoku_number}",
                            'step': int(game.steps),
                            'margin': round(tr['margin'], 4),
                            'under_threat': tr['under_threat'],
                            'max_tenpai_prob': round(tr['max_tenpai_prob'], 4),
                            'ess': round(tr['ess'], 2),
                            'sys1_cand': _format_cand(s1_cand),
                            'search_cand': _format_cand(mb_cand),
                            'sys1_imm_ron': s1_imm_ron,
                            'sys1_imm_loss': s1_imm_loss,
                            'search_imm_ron': mb_imm_ron,
                            'search_imm_loss': mb_imm_loss,
                            'delta_pts_true_wall': round(delta_pts_true, 1),
                            'delta_pts_cf_mean': round(delta_pts_cf, 1),
                            'delta_pts_cf_se': round(float(np.std(pts_diffs, ddof=1) / np.sqrt(len(pts_diffs))) if len(pts_diffs) > 1 else 0.0, 1),
                            'delta_u_cf_mean': round(delta_u_cf, 5),
                        }
                        flip_records.append(flip_rec)
                        print(
                            f"  [FLIP #{len(flip_records):02d} {seed} s{seat} {flip_rec['round']}] "
                            f"m={flip_rec['margin']:.2f} thr={int(tr['under_threat'])} "
                            f"{flip_rec['sys1_cand']} -> {flip_rec['search_cand']} | "
                            f"imm_ron: {int(s1_imm_ron)}->{int(mb_imm_ron)} | "
                            f"d_pts(CF)={delta_pts_cf:+.0f} (true={delta_pts_true:+.0f}) d_U={delta_u_cf:+.4f}",
                            flush=True,
                        )

                    decisions.append({
                        'seed': seed,
                        'seat': seat,
                        'margin': float(tr['margin']),
                        'under_threat': bool(tr['under_threat']),
                        'flipped': bool(search_idx != sys1_idx),
                        'gated_out': bool(tr['gated_out']),
                        'sim_steps': int(step_cost),
                        'search_ms': float(ms_cost),
                        'ess': float(tr['ess']),
                        'tenpai_mae': float(tr['tenpai_mae']),
                        'delta_pts_cf': delta_pts_cf,
                        'delta_u_cf': delta_u_cf,
                        'delta_pts_true': delta_pts_true,
                        'delta_u_true': delta_u_true,
                    })
                    # Advance reference match along System-1 to keep state set policy-invariant
                    choices[pid] = sys1_idx
                game.step(choices)
        done_seeds.add(seed)
        tmp_prog = prog_file.with_suffix('.tmp.json')
        tmp_prog.write_text(json.dumps({
            'done_seeds': sorted(done_seeds),
            'decisions': decisions,
            'flips': flip_records,
        }, ensure_ascii=False), encoding='utf8')
        tmp_prog.replace(prog_file)
        print(
            f"[seed {s_idx}/{len(seeds)} ({seed})] decisions={len(decisions)} "
            f"always_flips={len(flip_records)} elapsed={time.perf_counter()-t_start:.1f}s",
            flush=True,
        )

    n_dec = len(decisions)
    n_matches = len(seeds) * 4
    total_always_steps = sum(d['sim_steps'] for d in decisions)
    all_seeds_arr = [d['seed'] for d in decisions]
    flip_seeds_arr = [f['seed'] for f in flip_records]

    # 1. Core Test 1: Does `always` search beat `System-1`?
    always_pts_per_dec = [d['delta_pts_cf'] for d in decisions]
    always_u_per_dec = [d['delta_u_cf'] for d in decisions]
    flip_pts = [f['delta_pts_cf_mean'] for f in flip_records]
    flip_u = [f['delta_u_cf_mean'] for f in flip_records]

    always_summary = {
        'matches': n_matches,
        'multi_option_decisions': n_dec,
        'total_flips': len(flip_records),
        'noise_gated_flips': sum(1 for d in decisions if d['gated_out']),
        'flip_rate': len(flip_records) / max(1, n_dec),
        'mean_ess': float(np.mean([d['ess'] for d in decisions])) if decisions else 0.0,
        'mean_tenpai_mae': float(np.mean([d['tenpai_mae'] for d in decisions])) if decisions else 0.0,
        'total_sim_steps': int(total_always_steps),
        'sys1_imm_ron_on_flips': sum(int(f['sys1_imm_ron']) for f in flip_records),
        'search_imm_ron_on_flips': sum(int(f['search_imm_ron']) for f in flip_records),
        'sys1_imm_ron_pts_saved': sum(f['sys1_imm_loss'] - f['search_imm_loss'] for f in flip_records),
        'per_flip_pts_cf': _paired_bootstrap_ci(flip_pts, clusters=flip_seeds_arr),
        'per_flip_rank_utility_cf': _paired_bootstrap_ci(flip_u, clusters=flip_seeds_arr),
        'per_decision_pts_cf': _paired_bootstrap_ci(always_pts_per_dec, clusters=all_seeds_arr),
        'per_match_expected_pts_gain': float(sum(always_pts_per_dec) / max(1, n_matches)),
        'per_match_expected_rank_utility_gain': float(sum(always_u_per_dec) / max(1, n_matches)),
        'positive_flip_fraction': float(np.mean([x > 0 for x in flip_pts])) if flip_pts else 0.0,
    }

    # 2. Core Test 2: Multi-point Selective Pareto Frontier MIBS(tau) vs sim_steps-matched Random
    pareto_points = []
    for tau in tau_values:
        tau_threat = max(tau, round(tau * 1.714, 4))  # 0.35 -> 0.60 ratio preserved
        trig_flags = [
            (d['margin'] < tau) or (d['under_threat'] and d['margin'] < tau_threat)
            for d in decisions
        ]
        mibs_steps = sum(d['sim_steps'] for d, t in zip(decisions, trig_flags) if t)
        budget_frac = mibs_steps / max(1, total_always_steps)

        # Paired per-decision excess of MIBS(tau) over exact sim_steps-matched Random(budget_frac):
        # At state i, MIBS gains (1_{trig_i} * delta_i), Random gains in expectation (budget_frac * delta_i)
        mibs_pts_i = [d['delta_pts_cf'] if t else 0.0 for d, t in zip(decisions, trig_flags)]
        mibs_u_i = [d['delta_u_cf'] if t else 0.0 for d, t in zip(decisions, trig_flags)]
        excess_pts_i = [(1.0 if t else 0.0 - budget_frac) * d['delta_pts_cf'] if False else
                        ((1.0 if t else 0.0) - budget_frac) * d['delta_pts_cf']
                        for d, t in zip(decisions, trig_flags)]
        excess_u_i = [((1.0 if t else 0.0) - budget_frac) * d['delta_u_cf']
                      for d, t in zip(decisions, trig_flags)]

        n_trig = sum(trig_flags)
        n_flips_tau = sum(1 for d, t in zip(decisions, trig_flags) if t and d['flipped'])
        tot_mibs_pts = float(sum(mibs_pts_i))
        tot_rand_pts = float(budget_frac * sum(always_pts_per_dec))

        pareto_points.append({
            'tau_margin': tau,
            'tau_margin_threat': tau_threat,
            'triggered': int(n_trig),
            'trigger_rate': n_trig / max(1, n_dec),
            'sim_steps': int(mibs_steps),
            'budget_fraction_of_always': budget_frac,
            'flips': int(n_flips_tau),
            'flip_capture_fraction': n_flips_tau / max(1, len(flip_records)),
            'value_capture_fraction_pts': (tot_mibs_pts / tot_rand_pts * budget_frac) if abs(sum(always_pts_per_dec)) > 1e-6 else 0.0,
            'mibs_pts_per_match': tot_mibs_pts / max(1, n_matches),
            'random_matched_pts_per_match': tot_rand_pts / max(1, n_matches),
            'mibs_minus_sys1_per_dec_pts': _paired_bootstrap_ci(mibs_pts_i, clusters=all_seeds_arr),
            'mibs_minus_random_per_dec_pts': _paired_bootstrap_ci(excess_pts_i, clusters=all_seeds_arr),
            'mibs_minus_random_per_dec_u': _paired_bootstrap_ci(excess_u_i, clusters=all_seeds_arr),
            'pts_gain_per_100k_sim_steps': (tot_mibs_pts / max(1, mibs_steps)) * 100000.0,
        })

    report = {
        'checkpoint': str(args.checkpoint.resolve()),
        'search_version': args.version,
        'calibration': agent.sys1.calibration,
        'engine': ENGINE_VERSION,
        'rules': RULE_FLAGS,
        'seeds': seeds,
        'cf_rollouts_per_flip': args.cf_rollouts,
        'elapsed_sec': round(time.perf_counter() - t_start, 2),
        'always_vs_sys1': always_summary,
        'pareto_frontier': pareto_points,
        'flips': flip_records,
    }
    out_file = args.output / 'counterfactual_report.json'
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')

    print('\n=== ALWAYS vs SYSTEM-1 COUNTERFACTUAL SUMMARY ===', flush=True)
    print(json.dumps(always_summary, indent=2, ensure_ascii=False), flush=True)
    print('\n=== SELECTIVE PARETO FRONTIER (MIBS vs BUDGET-MATCHED RANDOM) ===', flush=True)
    for pt in pareto_points:
        ex = pt['mibs_minus_random_per_dec_pts']
        ms = pt['mibs_minus_sys1_per_dec_pts']
        print(
            f"tau={pt['tau_margin']:.2f}/{pt['tau_margin_threat']:.2f} | "
            f"trig={pt['trigger_rate']:5.1%} budget={pt['budget_fraction_of_always']:5.1%} "
            f"flips={pt['flips']:2d}/{len(flip_records)} | "
            f"MIBS-Sys1={pt['mibs_pts_per_match']:+6.1f} pts/match (t={ms['t_stat']:+.2f}) | "
            f"MIBS-Rand={pt['mibs_pts_per_match']-pt['random_matched_pts_per_match']:+6.1f} pts/match "
            f"(t={ex['t_stat']:+.2f}, eff={pt['pts_gain_per_100k_sim_steps']:+.1f} pts/100k_steps)",
            flush=True,
        )
    print('Saved:', out_file, flush=True)


if __name__ == '__main__':
    main()
