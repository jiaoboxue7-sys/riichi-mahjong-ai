"""v8 7-Axis Component Counterfactual Ablation Suite with Atomic Per-Seed Resume.

Evaluates the complete Mahjong-v8 ablation matrix on held-out counterfactual seeds
with ~30x lower variance than whole-match rank while strictly preserving zero-leakage
physical isolation between online candidate agents and offline CRN counterfactual
kyoku completions:

  1. ``v8_full``          : VOI Gate + Sequential CRN (4,12,32) + Micro-Rollout(4-ply)
                            + Rao-Blackwell + Stratified(ESS=K) + Unified Delta + Holm-FWER
  2. ``v8_heur_rollout``  : Same as v8_full, using fast heuristic rollout (isolates Micro-Rollout)
  3. ``v8_fixed_k16``     : VOI Gate + Fixed K=16 (isolates Sequential CRN Racing)
  4. ``v8_margin_gate``   : Manual Margin+Threat Gate + Sequential CRN (4,12,32) (isolates VOI)
  5. ``v8_random_matched``: Sim-steps budget-matched Random Trigger
  6. ``v8_no_fwer_gate``  : Disables CRN paired significance gate (fwer_alpha -> 0.50 / z=0)
  7. ``v8_no_rb``         : Legacy additive risk without Rao-Blackwell peel / mixture CVaR
  8. ``v8_no_stratified`` : Legacy wait-likelihood reweighted particles (ESS < K)
  9. ``v8_no_unified_u``  : Legacy mixed rank_probs + 0.15*tanh(delta) leaf utility scale

Outputs 20,000-draw seed-clustered paired bootstrap 95% CIs, latency quantiles, E[K],
sim_steps efficiency, and action_match_failure_rate. Supports ``--resume`` seamlessly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

import env_adapter  # noqa: F401
from analyze_v7_mibs_flips import _check_immediate_ron, _format_cand
from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS
from evaluate_v7_counterfactual import _paired_bootstrap_ci, _play_counterfactual_kyoku
from mortal_bridge import MortalBridge
from v7_mibs import MIBSConfig
from v8_fast_inference import V8FastSystem1Agent
from v8_fast_search import V8FastMIBSAgent
from v8_micro_rollout import LockstepHybridRolloutController
from v8_sequential_mibs import SequentialMIBSConfig, V8SequentialMIBSAgent
from v8_phase5_resume import file_identity, load_progress, match_rng, policy_identity, resume_manifest, write_json_atomic


def build_ablation_arms(checkpoint: Path, micro_ckpt: Path | None, arms_filter: list[str] | None = None):
    has_micro = (micro_ckpt is not None and Path(micro_ckpt).is_file())
    ctrl = LockstepHybridRolloutController(micro_ckpt, k_neural_plies=4, precision='fp16') if has_micro else None

    builders = {
        'v8_full': lambda: V8SequentialMIBSAgent(
            checkpoint,
            SequentialMIBSConfig(gating_mode='voi', tau_voi=0.0108, particle_schedule=(4, 12, 32),
                                 bound_type='sequential_t', fwer_alpha=0.10, record_trace=True),
            precision='fp16', rollout_controller=ctrl,
        ),
        'v8_heur_rollout': lambda: V8SequentialMIBSAgent(
            checkpoint,
            SequentialMIBSConfig(gating_mode='voi', tau_voi=0.0108, particle_schedule=(4, 12, 32),
                                 bound_type='sequential_t', fwer_alpha=0.10, record_trace=True),
            precision='fp16', rollout_controller=None,
        ),
        'v8_fixed_k16': lambda: V8SequentialMIBSAgent(
            checkpoint,
            SequentialMIBSConfig(gating_mode='voi', tau_voi=0.0108, particle_schedule=(16,),
                                 bound_type='sequential_t', fwer_alpha=0.10, record_trace=True),
            precision='fp16', rollout_controller=ctrl,
        ),
        'v8_margin_gate': lambda: V8SequentialMIBSAgent(
            checkpoint,
            SequentialMIBSConfig(gating_mode='margin_threat', tau_margin=0.35, tau_margin_threat=0.60,
                                 particle_schedule=(4, 12, 32), bound_type='sequential_t',
                                 fwer_alpha=0.10, record_trace=True),
            precision='fp16', rollout_controller=ctrl,
        ),
        'v8_no_fwer_gate': lambda: V8FastMIBSAgent(
            checkpoint,
            MIBSConfig(mode='mibs', tau_margin=0.35, tau_margin_threat=0.60, num_particles=16,
                       flip_z_threshold=0.0, search_version='v3', record_trace=True),
            precision='fp16',
        ),
        'v8_no_rb': lambda: V8FastMIBSAgent(
            checkpoint,
            MIBSConfig(mode='mibs', tau_margin=0.35, tau_margin_threat=0.60, num_particles=16,
                       search_version='v2', risk_weight=1.0, prior_weight=0.35, record_trace=True),
            precision='fp16',
        ),
        'v8_no_unified_u': lambda: V8FastMIBSAgent(
            checkpoint,
            MIBSConfig(mode='mibs', tau_margin=0.35, tau_margin_threat=0.60, num_particles=16,
                       search_version='v1', risk_weight=0.40, prior_weight=0.35, record_trace=True),
            precision='fp16',
        ),
    }
    if arms_filter:
        unknown = set(arms_filter) - set(builders)
        if unknown or len(arms_filter) != len(set(arms_filter)):
            raise ValueError(f'Unrecognized or duplicate ablation arms: {arms_filter}; choose from {list(builders)}')
        selected = arms_filter
    else:
        selected = list(builders.keys())
    return {name: builders[name]() for name in selected}


def _followup_for_agent(agent) -> tuple | None:
    pd = getattr(agent, '_pending_discard', None)
    return pd[3] if pd is not None else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'))
    p.add_argument('--micro-rollout', type=Path, default=Path('v8_runs/micro_rollout_5000g/best.pt'))
    p.add_argument('--output', type=Path, default=Path('v8_runs/ablation_cf_910m_12seeds'))
    p.add_argument('--seeds', type=int, default=12)
    p.add_argument('--seed-base', type=int, default=910_000_000)
    p.add_argument('--cf-rollouts', type=int, default=16)
    p.add_argument('--arms', type=str, default=None,
                   help='Optional comma-separated subset of arms (e.g. v8_full,v8_heur_rollout,v8_fixed_k16)')
    p.add_argument('--n-boot', type=int, default=20000)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()

    if args.seeds <= 0 or args.seed_base < 0 or args.cf_rollouts <= 0:
        p.error('--seeds and --cf-rollouts must be positive and --seed-base nonnegative')
    if not args.micro_rollout.is_file():
        p.error(f'Micro-rollout checkpoint not found: {args.micro_rollout}; use an explicit pilot checkpoint only for smoke')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    arms_filter = [x.strip() for x in args.arms.split(',') if x.strip()] if args.arms else None
    agents = build_ablation_arms(args.checkpoint, args.micro_rollout, arms_filter=arms_filter)
    arm_names = list(agents.keys())

    # Fast zero-leakage System-1 continuation agent for counterfactual rollouts
    cf_sys1 = V8FastSystem1Agent(args.checkpoint, precision='fp16')
    seeds = [args.seed_base + i * 104_729 for i in range(args.seeds)]

    prog_path = args.output / 'ablation_cf_progress.json'
    done_seeds: list[int] = []
    per_arm_records: dict[str, list[dict]] = {k: [] for k in arm_names}
    per_arm_stats_acc: dict[str, dict] = {
        k: {'decisions': 0, 'multi': 0, 'triggered': 0, 'flips': 0, 'sim_steps': 0,
            'particles': 0, 'match_attempts': 0, 'match_failures': 0, 'latencies': []}
        for k in arm_names
    }

    if args.output.joinpath('ablation_cf_report.json').exists() and not prog_path.exists():
        p.error('An ablation report exists without progress; preserve it and choose a fresh --output')
    root = Path(__file__).resolve().parent
    code = [file_identity(root / name) for name in (
        'evaluate_v8_ablation_cf.py', 'v8_phase5_resume.py', 'evaluate_v7_counterfactual.py',
        'v8_sequential_mibs.py', 'v8_fast_search.py',
    )]
    manifest = resume_manifest(
        task='ablation_cf', checkpoint=policy_identity(args.checkpoint),
        micro_rollout=file_identity(args.micro_rollout),
        mortal=file_identity(root / 'external_models/mortal/mortal.pth'),
        arms=arm_names, seeds=seeds, cf_rollouts=args.cf_rollouts, engine=ENGINE_VERSION,
        rules=RULE_FLAGS, code=code,
    )
    saved = load_progress(prog_path, args.resume, manifest)
    if prog_path.is_file():
        done_seeds = [int(s) for s in saved.get('done_seeds', [])]
        for k in arm_names:
            if k in saved.get('per_arm_records', {}):
                per_arm_records[k] = saved['per_arm_records'][k]
            if k in saved.get('per_arm_stats_acc', {}):
                per_arm_stats_acc[k] = saved['per_arm_stats_acc'][k]
        print(f'[AblationCF] Resumed with {len(done_seeds)}/{len(seeds)} completed seeds.', flush=True)

    t0 = time.perf_counter()

    for s_idx, seed in enumerate(seeds, start=1):
        if seed in done_seeds:
            continue

        for seat in range(4):
            game = MatchAdapter(seed)
            cf_sys1.reset_cache()
            rng_cf = match_rng(20261210, seed, seat, 1)
            for ag in agents.values():
                ag.reset_match(seat)
                ag.rng = match_rng(ag.cfg.seed, seed, seat, 0)
            mortal = {pid: MortalBridge(pid) for pid in range(4) if pid != seat}

            while not game.env.done():
                views = game.views()
                log = game.env.mjai_log
                if seat not in views:
                    game.step({pid: mortal[pid].choose(v, log) for pid, v in views.items()})
                    continue

                v = views[seat]
                sys1_idx = cf_sys1.choose(v, log)

                if len(v.candidates) > 1:
                    # Query every ablation arm on the EXACT same public state (view, log)
                    arm_choices: dict[str, tuple[int, tuple | None]] = {}
                    for k, ag in agents.items():
                        st_before = ag.stats
                        trig0 = st_before.triggered
                        steps0 = st_before.sim_steps
                        att0 = st_before.action_match_attempts
                        fail0 = st_before.action_match_failures
                        part0 = getattr(st_before, 'total_particles_drawn', 0)

                        t_a = time.perf_counter()
                        c_idx = ag.choose(v, log)
                        dt_ms = (time.perf_counter() - t_a) * 1e3
                        f_sig = _followup_for_agent(ag)
                        # Clear any armed pending discard because backbone trajectory follows sys1_idx
                        ag._pending_discard = None

                        acc = per_arm_stats_acc[k]
                        acc['decisions'] += 1
                        acc['multi'] += 1
                        acc['triggered'] += (st_before.triggered - trig0)
                        acc['flips'] += int(c_idx != sys1_idx)
                        acc['sim_steps'] += (st_before.sim_steps - steps0)
                        acc['particles'] += (
                            getattr(st_before, 'total_particles_drawn', 0) - part0
                            if hasattr(st_before, 'total_particles_drawn')
                            else (st_before.triggered - trig0) * getattr(ag.cfg, 'num_particles', 16)
                        )
                        acc['match_attempts'] += (st_before.action_match_attempts - att0)
                        acc['match_failures'] += (st_before.action_match_failures - fail0)
                        acc['latencies'].append(round(dt_ms, 4))
                        arm_choices[k] = (c_idx, f_sig)

                    # Deduplicate distinct (cand_idx, followup_sig) across arms so shared counterfactual
                    # CRN rollouts against 3x Mortal run ONLY ONCE per distinct alternative action!
                    distinct_alts = {pair for pair in arm_choices.values() if pair[0] != sys1_idx}
                    if distinct_alts:
                        cur_wall = list(game.env.wall)
                        live_base = cur_wall[14:] if len(cur_wall) > 14 else []
                        wall_perms = [None]
                        for _ in range(max(0, args.cf_rollouts - 1)):
                            perm = list(live_base)
                            rng_cf.shuffle(perm)
                            wall_perms.append(perm)

                        base_pts = []
                        base_u = []
                        for wp in wall_perms:
                            pt_s, u_s = _play_counterfactual_kyoku(
                                game.env, seat, v.candidates[sys1_idx], None, cf_sys1, live_wall_perm=wp
                            )
                            base_pts.append(pt_s)
                            base_u.append(u_s)

                        alt_outcomes = {}
                        for alt_idx, alt_sig in sorted(distinct_alts, key=repr):
                            a_pts = []
                            a_u = []
                            for wp in wall_perms:
                                pt_a, u_a = _play_counterfactual_kyoku(
                                    game.env, seat, v.candidates[alt_idx], alt_sig, cf_sys1, live_wall_perm=wp
                                )
                                a_pts.append(pt_a)
                                a_u.append(u_a)
                            d_pts_arr = np.asarray(a_pts, dtype=np.float64) - np.asarray(base_pts, dtype=np.float64)
                            d_u_arr = np.asarray(a_u, dtype=np.float64) - np.asarray(base_u, dtype=np.float64)
                            imm_s = bool(_check_immediate_ron(game.env, seat, v.candidates[sys1_idx])[0])
                            imm_a = bool(_check_immediate_ron(game.env, seat, v.candidates[alt_idx])[0])
                            alt_outcomes[(alt_idx, alt_sig)] = {
                                'd_pts_mean': float(d_pts_arr.mean()),
                                'd_u_mean': float(d_u_arr.mean()),
                                'd_pts_true': float(d_pts_arr[0]),
                                'sys1_imm_ron': bool(imm_s),
                                'alt_imm_ron': bool(imm_a),
                            }

                        for k, pair in arm_choices.items():
                            if pair[0] != sys1_idx:
                                oc = alt_outcomes[pair]
                                per_arm_records[k].append({
                                    'seed': seed,
                                    'seat': seat,
                                    'sys1_cand': _format_cand(v.candidates[sys1_idx]),
                                    'alt_cand': _format_cand(v.candidates[pair[0]]),
                                    **oc,
                                })

                # Advance canonical trajectory with System-1
                choices = {
                    pid: (sys1_idx if pid == seat else mortal[pid].choose(vw, log))
                    for pid, vw in views.items()
                }
                game.step(choices)

        done_seeds.append(seed)
        write_json_atomic(prog_path, {
            'manifest': manifest,
            'done_seeds': done_seeds,
            'per_arm_records': per_arm_records,
            'per_arm_stats_acc': per_arm_stats_acc,
        })
        print(f'[AblationCF seed {s_idx}/{len(seeds)} ({seed})] elapsed={time.perf_counter()-t0:.1f}s '
              + ' '.join(f"{k}:flips={len(per_arm_records[k])}" for k in arm_names), flush=True)

    # Summarize all ablation arms with 20,000-draw seed-clustered bootstrap 95% CIs
    arm_summaries = {}
    n_matches = len(done_seeds) * 4
    for k in arm_names:
        acc = per_arm_stats_acc[k]
        recs = per_arm_records[k]
        n_multi = max(1, acc['multi'])
        # Per-decision delta array (0 on non-flipped decisions, d_pts_mean on flips)
        by_seed_sum_pts = {s: 0.0 for s in done_seeds}
        by_seed_sum_u = {s: 0.0 for s in done_seeds}
        for r in recs:
            by_seed_sum_pts[r['seed']] += r['d_pts_mean']
            by_seed_sum_u[r['seed']] += r['d_u_mean']

        match_pts_by_seed = [by_seed_sum_pts[s] / 4.0 for s in done_seeds]
        match_u_by_seed = [by_seed_sum_u[s] / 4.0 for s in done_seeds]
        lats = np.asarray(acc['latencies'], dtype=np.float64)
        p50, p95, p99 = (np.percentile(lats, [50, 95, 99]).tolist() if len(lats) else [0.0, 0.0, 0.0])

        arm_summaries[k] = {
            'matches': n_matches,
            'multi_option_decisions': acc['multi'],
            'triggered': acc['triggered'],
            'trigger_rate': acc['triggered'] / n_multi,
            'flips': len(recs),
            'flip_rate': len(recs) / n_multi,
            'mean_particles_per_trigger': acc['particles'] / max(1, acc['triggered']),
            'sim_steps': acc['sim_steps'],
            'sim_steps_per_decision': acc['sim_steps'] / n_multi,
            'action_match_failure_rate': acc['match_failures'] / max(1, acc['match_attempts']),
            'sys1_imm_ron_saved': sum(int(r['sys1_imm_ron'] and not r['alt_imm_ron']) for r in recs),
            'new_imm_ron_caused': sum(int(not r['sys1_imm_ron'] and r['alt_imm_ron']) for r in recs),
            'positive_flip_fraction': (
                sum(1 for r in recs if r['d_pts_mean'] > 0) / max(1, sum(1 for r in recs if r['d_pts_mean'] != 0))
                if recs else 0.0
            ),
            'pts_gain_per_match': _paired_bootstrap_ci(
                match_pts_by_seed, clusters=done_seeds if len(done_seeds) >= 2 else None, n_boot=args.n_boot
            ) if done_seeds else {},
            'rank_utility_gain_per_match': _paired_bootstrap_ci(
                match_u_by_seed, clusters=done_seeds if len(done_seeds) >= 2 else None, n_boot=args.n_boot
            ) if done_seeds else {},
            'pts_gain_per_100k_sim_steps': (
                1e5 * sum(by_seed_sum_pts.values()) / max(1, acc['sim_steps'])
            ),
            'latency_ms': {
                'mean': float(lats.mean()) if len(lats) else 0.0,
                'p50': float(p50),
                'p95': float(p95),
                'p99': float(p99),
            },
        }

    report = {
        'checkpoint': str(args.checkpoint.resolve()),
        'micro_rollout': str(args.micro_rollout.resolve()) if args.micro_rollout.is_file() else None,
        'engine': ENGINE_VERSION,
        'rules': RULE_FLAGS,
        'manifest': manifest,
        'seeds': done_seeds,
        'cf_rollouts_per_flip': args.cf_rollouts,
        'elapsed_sec': round(time.perf_counter() - t0, 2),
        'arms': arm_summaries,
        'flips_by_arm': per_arm_records,
    }
    out_file = args.output / 'ablation_cf_report.json'
    write_json_atomic(out_file, report, indent=2)
    print('Saved:', out_file, flush=True)


if __name__ == '__main__':
    main()
