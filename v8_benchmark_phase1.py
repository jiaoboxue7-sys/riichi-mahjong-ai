"""Phase-1 head-to-head latency & decision-parity benchmark: V7MIBSAgent vs V8FastMIBSAgent.

Runs strictly on DEV seeds (720000000 + i*104729). Saves JSON report to
``v8_runs/phase1_benchmark/phase1_report.json``.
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
from v7_mibs import MIBSConfig, V7MIBSAgent
import v8_fast_search
from v8_fast_search import V8FastMIBSAgent

DEV_SEED_BASE = 720000000
SEED_STRIDE = 104729


def quantiles(xs):
    if not xs:
        return {'n': 0, 'mean': 0.0, 'p50': 0.0, 'p95': 0.0, 'p99': 0.0}
    a = np.asarray(xs, dtype=np.float64)
    p50, p95, p99 = np.percentile(a, [50, 95, 99])
    return {'n': int(len(a)), 'mean': float(a.mean()), 'p50': float(p50),
            'p95': float(p95), 'p99': float(p99)}


def run_bench(agent, label: str, seconds: float, warmup_sec: float = 2.5):
    # Warmup
    t_w = time.perf_counter() + warmup_sec
    g_w = MatchAdapter(DEV_SEED_BASE + 888 * SEED_STRIDE)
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
    out = {
        'label': label,
        'elapsed_sec': round(elapsed, 2),
        'decisions': len(lat['all']),
        'trigger_rate': st.triggered / max(1, st.multi_option_decisions),
        'triggered': st.triggered,
        'flips': st.flips,
        'sim_steps_per_trigger': st.sim_steps / max(1, st.triggered),
        'leaf_evals_per_trigger': st.leaf_evals / max(1, st.triggered),
        'mean_sys1_ms': st.system1_ms / max(1, st.total_decisions - st.followup_discards),
        'mean_search_ms_per_trigger': st.search_ms / max(1, st.triggered),
        'action_match_failure_rate': st.action_match_failures / max(1, st.action_match_attempts),
        'latency_ms': {k: quantiles(v) for k, v in lat.items()},
    }
    print(f"[{label:18s}] dec={out['decisions']:4d} trig={out['trigger_rate']:5.1%} "
          f"sys1={out['mean_sys1_ms']:5.2f}ms search/trig={out['mean_search_ms_per_trigger']:6.2f}ms | "
          f"fast(mean/p50/p95)={out['latency_ms'].get('fast_path', quantiles([]))['mean']:.2f}/"
          f"{out['latency_ms'].get('fast_path', quantiles([]))['p50']:.2f}/"
          f"{out['latency_ms'].get('fast_path', quantiles([]))['p95']:.2f}ms | "
          f"all(mean/p50/p95)={out['latency_ms']['all']['mean']:.2f}/"
          f"{out['latency_ms']['all']['p50']:.2f}/{out['latency_ms']['all']['p95']:.2f}ms",
          flush=True)
    return out


def profile_v8_search_submodules(ckpt: Path, n_searches: int = 50):
    """Exact per-submodule timing breakdown of V8FastMIBSAgent on triggered searches."""
    timers = defaultdict(float)
    counts = defaultdict(int)

    agent = V8FastMIBSAgent(ckpt, config=MIBSConfig(mode='always', num_particles=16, rollout_plies=12))

    # Warmup 5 searches so leaf CUDA graphs are already captured
    g_w = MatchAdapter(DEV_SEED_BASE + 777 * SEED_STRIDE)
    w_cnt = 0
    while not g_w.env.done() and w_cnt < 6:
        vs = g_w.views()
        for p, v in vs.items():
            if len(v.candidates) > 1 and w_cnt < 6:
                _ = agent.choose(v, g_w.env.mjai_log)
                w_cnt += 1
        g_w.step({p: 0 for p in vs})

    orig_encode_view = agent.sys1.encode_view
    orig_infer_sys1 = agent.sys1.runner.infer_system1
    orig_build_env = agent._build_base_env
    orig_sample = v8_fast_search.sample_belief_particles
    orig_encode_leaf = v8_fast_search.encode_leaf_direct_v8
    orig_infer_leaf = agent.sys1.runner.infer_leaf_values
    orig_rollout = v8_fast_search.fast_rollout_action_v8

    def wrap(fn, key):
        def w(*a, **kw):
            t = time.perf_counter()
            r = fn(*a, **kw)
            timers[key] += (time.perf_counter() - t) * 1e3
            counts[key] += 1
            return r
        return w

    agent.sys1.encode_view = wrap(orig_encode_view, '1_sys1_incremental_encode')
    agent.sys1.runner.infer_system1 = wrap(orig_infer_sys1, '2_sys1_gpu_cudagraph')
    agent._build_base_env = wrap(orig_build_env, '3_shadow_env_rebuild')
    v8_fast_search.sample_belief_particles = wrap(orig_sample, '4_belief_particle_sampling')
    v8_fast_search.fast_rollout_action_v8 = wrap(orig_rollout, '5_rollout_policy_v8')
    v8_fast_search.encode_leaf_direct_v8 = wrap(orig_encode_leaf, '6_leaf_direct_encode')
    agent.sys1.runner.infer_leaf_values = wrap(orig_infer_leaf, '7_leaf_value_gpu_cudagraph')

    try:
        agent.stats = type(agent.stats)()
        g = MatchAdapter(DEV_SEED_BASE)
        agent.reset_match(0)
        m = {p: MortalBridge(p) for p in (1, 2, 3)}
        while not g.env.done() and agent.stats.triggered < n_searches:
            vs = g.views()
            log = g.env.mjai_log
            choices = {}
            for p, v in vs.items():
                if p == 0:
                    t = time.perf_counter()
                    choices[p] = agent.choose(v, log)
                    if len(v.candidates) > 1:
                        timers['total_triggered_decision'] += (time.perf_counter() - t) * 1e3
                        counts['total_triggered_decision'] += 1
                else:
                    choices[p] = m[p].choose(v, log)
            g.step(choices)
    finally:
        v8_fast_search.sample_belief_particles = orig_sample
        v8_fast_search.fast_rollout_action_v8 = orig_rollout
        v8_fast_search.encode_leaf_direct_v8 = orig_encode_leaf

    trig = max(1, counts['total_triggered_decision'])
    breakdown = {
        k: {'calls': counts[k], 'total_ms': round(timers[k], 2), 'ms_per_trigger': round(timers[k] / trig, 3)}
        for k in sorted(timers)
    }
    used = sum(timers[k] for k in timers if k != 'total_triggered_decision')
    breakdown['8_rust_env_step_clone_and_rb_cvar'] = {
        'calls': agent.stats.sim_steps,
        'total_ms': round(max(0.0, timers['total_triggered_decision'] - used), 2),
        'ms_per_trigger': round(max(0.0, timers['total_triggered_decision'] - used) / trig, 3),
    }
    print('\n=== Phase-1 V8 Per-Module Breakdown (K=16, 12 plies) ===')
    for k, v in sorted(breakdown.items()):
        print(f"  {k:40s} calls={v['calls']:6d}  ms/trig={v['ms_per_trigger']:7.3f}")
    return breakdown


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'))
    p.add_argument('--seconds', type=float, default=12.0)
    p.add_argument('--output', type=Path, default=Path('v8_runs/phase1_benchmark'))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    res = {
        'v7_sys1': run_bench(V7MIBSAgent(args.checkpoint, MIBSConfig(mode='never')), 'v7_sys1', args.seconds),
        'v8_sys1_fp16': run_bench(V8FastMIBSAgent(args.checkpoint, MIBSConfig(mode='never'), precision='fp16'),
                                  'v8_sys1_fp16', args.seconds),
        'v7_mibs_k16': run_bench(V7MIBSAgent(args.checkpoint, MIBSConfig(mode='mibs')), 'v7_mibs_k16', args.seconds),
        'v8_mibs_k16': run_bench(V8FastMIBSAgent(args.checkpoint, MIBSConfig(mode='mibs'), precision='fp16'),
                                 'v8_mibs_k16', args.seconds),
        'v8_submodule_breakdown_k16': profile_v8_search_submodules(args.checkpoint, n_searches=50),
    }

    # Exact decision agreement check on shared states (FP32 V8 vs V7)
    a7 = V7MIBSAgent(args.checkpoint, MIBSConfig(mode='mibs', seed=20261210))
    a8 = V8FastMIBSAgent(args.checkpoint, MIBSConfig(mode='mibs', seed=20261210), precision='fp32')
    g = MatchAdapter(DEV_SEED_BASE)
    agree = 0
    total = 0
    while not g.env.done() and total < 120:
        vs = g.views()
        log = g.env.mjai_log
        choices = {}
        for pid, v in vs.items():
            if pid == 0:
                c7 = a7.choose(v, log)
                c8 = a8.choose(v, log)
                agree += int(c7 == c8)
                total += 1
                choices[pid] = c7
            else:
                choices[pid] = 0
        g.step(choices)
    res['mibs_fp32_exact_decision_agreement'] = {'agree': agree, 'total': total, 'rate': agree / max(1, total)}
    print(f"\nMIBS v3 vs V8-Fast(FP32) exact decision agreement: {agree}/{total} ({agree/max(1,total):.1%})")

    out_path = args.output / 'phase1_report.json'
    out_path.write_text(json.dumps(res, indent=2), encoding='utf8')
    print('Saved:', out_path)


if __name__ == '__main__':
    main()
