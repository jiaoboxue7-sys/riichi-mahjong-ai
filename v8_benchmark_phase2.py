"""Phase-2 benchmark: Sequential Anytime CRN Racing (K = 4 -> 12 -> 32) & VOI vs Margin gating.

Measures end-to-end latency distribution (fast_path, mean, P50, P95, P99), stage stopping
fractions (K=4 / K=12 / K=32, futility / confidence / max_k), E[K], sim_steps/decision,
and candidate pruning rate on DEV seeds (720000000).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch

import env_adapter  # noqa: F401
from env_adapter import MatchAdapter
from mortal_bridge import MortalBridge
from v8_sequential_mibs import SequentialMIBSConfig, V8SequentialMIBSAgent

DEV_SEED_BASE = 720000000
SEED_STRIDE = 104729


def quantiles(xs):
    if not xs:
        return {'n': 0, 'mean': 0.0, 'p50': 0.0, 'p95': 0.0, 'p99': 0.0}
    a = np.asarray(xs, dtype=np.float64)
    p50, p95, p99 = np.percentile(a, [50, 95, 99])
    return {'n': int(len(a)), 'mean': float(a.mean()), 'p50': float(p50),
            'p95': float(p95), 'p99': float(p99)}


def run_seq_bench(agent: V8SequentialMIBSAgent, label: str, seconds: float, warmup_sec: float = 3.0):
    # Pre-warm CUDA graphs across all leaf batch buckets (4, 8, 12, 20, 32, 48, 64)
    t_w = time.perf_counter() + warmup_sec
    g_w = MatchAdapter(DEV_SEED_BASE + 901 * SEED_STRIDE)
    agent.reset_match(0)
    m_w = {p: MortalBridge(p) for p in (1, 2, 3)}
    while not g_w.env.done() and time.perf_counter() < t_w:
        vs = g_w.views()
        g_w.step({p: (agent.choose(v, g_w.env.mjai_log) if p == 0 else m_w[p].choose(v, g_w.env.mjai_log))
                  for p, v in vs.items()})

    agent.stats = type(agent.stats)()
    agent.rng = np.random.default_rng(agent.cfg.seed)

    lat = defaultdict(list)
    t_end = time.perf_counter() + seconds
    t0 = time.perf_counter()
    stop = False
    for i in range(200):
        seed = DEV_SEED_BASE + i * SEED_STRIDE
        for seat in range(4):
            game = MatchAdapter(seed)
            agent.reset_match(seat)
            mortal = {p: MortalBridge(p) for p in range(4) if p != seat}
            while not game.env.done():
                if time.perf_counter() >= t_end:
                    stop = True
                    break
                vs = game.views()
                log = game.env.mjai_log
                choices = {}
                for p, v in vs.items():
                    if p == seat:
                        tr0 = agent.stats.triggered
                        fo0 = agent.stats.followup_discards
                        ts = time.perf_counter()
                        choices[p] = agent.choose(v, log)
                        dt = (time.perf_counter() - ts) * 1e3
                        if len(v.candidates) <= 1:
                            cat = 'single'
                        elif agent.stats.followup_discards != fo0:
                            cat = 'followup'
                        elif agent.stats.triggered != tr0:
                            cat = 'triggered'
                        else:
                            cat = 'fast_path'
                        lat[cat].append(dt)
                        lat['all'].append(dt)
                    else:
                        choices[p] = mortal[p].choose(v, log)
                game.step(choices)
            if stop:
                break
        if stop:
            break

    elapsed = time.perf_counter() - t0
    st = agent.stats
    trig = max(1, st.triggered)
    out = {
        'label': label,
        'elapsed_sec': round(elapsed, 2),
        'decisions': len(lat['all']),
        'multi_option_decisions': st.multi_option_decisions,
        'triggered': st.triggered,
        'trigger_rate': st.triggered / max(1, st.multi_option_decisions),
        'flips': st.flips,
        'noise_gated_flips': st.noise_gated_flips,
        'mean_particles_per_trigger': st.total_particles_drawn / trig,
        'mean_ess': st.ess_sum / trig,
        'stage_stop_counts': {str(k): v for k, v in sorted(st.stage_stop_counts.items())},
        'stop_reasons': {
            'futility': st.futility_stops,
            'confidence': st.confidence_stops,
            'max_k': st.max_k_stops,
        },
        'candidates_pruned': st.candidates_pruned,
        'sim_steps': st.sim_steps,
        'sim_steps_per_decision': st.sim_steps / max(1, st.total_decisions),
        'sim_steps_per_trigger': st.sim_steps / trig,
        'leaf_evals_per_trigger': st.leaf_evals / trig,
        'action_match_failure_rate': st.action_match_failures / max(1, st.action_match_attempts),
        'mean_sys1_ms': st.system1_ms / max(1, st.total_decisions - st.followup_discards),
        'mean_search_ms_per_trigger': st.search_ms / trig,
        'latency_ms': {k: quantiles(v) for k, v in lat.items()},
    }
    a = out['latency_ms']['all']
    f = out['latency_ms'].get('fast_path', quantiles([]))
    print(
        f"[{label:22s}] dec={out['decisions']:4d} trig={out['trigger_rate']:5.1%} "
        f"E[K]={out['mean_particles_per_trigger']:5.2f} stops={out['stage_stop_counts']} "
        f"(fut={st.futility_stops}/conf={st.confidence_stops}/max={st.max_k_stops}) "
        f"steps/trig={out['sim_steps_per_trigger']:5.0f} | "
        f"fast={f['mean']:.2f}ms | all(mean/p50/p95/p99)={a['mean']:.2f}/{a['p50']:.2f}/{a['p95']:.2f}/{a['p99']:.2f}ms",
        flush=True,
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'))
    p.add_argument('--seconds', type=float, default=15.0)
    p.add_argument('--output', type=Path, default=Path('v8_runs/phase2_benchmark'))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    arms = {
        'v8_fixed_k16_margin': SequentialMIBSConfig(
            gating_mode='margin_threat', particle_schedule=(16,), fwer_alpha=0.10
        ),
        'v8_seq_4_12_32_margin': SequentialMIBSConfig(
            gating_mode='margin_threat', particle_schedule=(4, 12, 32), bound_type='sequential_t', fwer_alpha=0.10
        ),
        'v8_seq_4_12_32_voi': SequentialMIBSConfig(
            gating_mode='voi', tau_voi=0.0082, particle_schedule=(4, 12, 32), bound_type='sequential_t', fwer_alpha=0.10
        ),
        'v8_seq_4_12_32_eb': SequentialMIBSConfig(
            gating_mode='voi', tau_voi=0.0082, particle_schedule=(4, 12, 32), bound_type='empirical_bernstein', fwer_alpha=0.10
        ),
    }

    report = {}
    for name, cfg in arms.items():
        ag = V8SequentialMIBSAgent(args.checkpoint, config=cfg, precision='fp16')
        report[name] = run_seq_bench(ag, name, args.seconds)

    out = args.output / 'phase2_report.json'
    out.write_text(json.dumps(report, indent=2), encoding='utf8')
    print('Saved:', out)


if __name__ == '__main__':
    main()
