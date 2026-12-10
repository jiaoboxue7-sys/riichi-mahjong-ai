"""v8 Phase-0 baseline latency profiler for v7 System-1 + MIBS v3.

Read-only instrumentation: no v7 source file is modified. Timers are attached
at runtime by wrapping module-level functions, agent methods, the model's
forward and a forwarding proxy around the shadow RiichiEnv. System-1's
``evaluate_view`` is replaced by a line-for-line instrumented copy whose
outputs are checked against the original on the first decisions.

Phases (all on DEV seeds 720000000 + i*104729, never confirmation seeds):
  A0  mode=mibs   uninstrumented   -> true end-to-end latency distribution
  C0  mode=always uninstrumented   -> true per-search latency (overhead reference)
  A   mode=mibs   instrumented     -> hierarchical breakdown of a realistic mix
  B   mode=always instrumented     -> dense breakdown of the search path
  D   model micro-benchmarks       -> fp32/bf16/fp16, B=1/leaf batch, kernel counts,
                                      CUDA-graph capture feasibility, ORT providers
Usage:
  python -u v8_profile_latency.py --checkpoint v7_runs/full_5000g_aug6x/best.pt --seconds 30
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

import env_adapter  # noqa: F401  (puts .test_deps on sys.path)
from env_adapter import MatchAdapter
from mortal_bridge import MortalBridge
import v7_agent
import v7_features
import v7_mibs
from v6_policy import FEATURE_V1, FEATURE_V2
from v7_mibs import MIBSConfig, V7MIBSAgent

DEV_SEED_BASE = 720000000
SEED_STRIDE = 104729


# ----------------------------------------------------------------------------
# Hierarchical (inclusive / exclusive) wall-clock profiler
# ----------------------------------------------------------------------------
class HProf:
    def __init__(self):
        self.enabled = False
        self.reset()

    def reset(self):
        self.stack = []
        self.incl = defaultdict(float)
        self.excl = defaultdict(float)
        self.calls = defaultdict(int)

    def enter(self, name):
        if self.enabled:
            self.stack.append([name, time.perf_counter(), 0.0])

    def exit(self):
        if not self.enabled:
            return
        name, t0, child = self.stack.pop()
        dt = (time.perf_counter() - t0) * 1e3
        path = '/'.join([s[0] for s in self.stack] + [name])
        self.incl[path] += dt
        self.excl[path] += dt - child
        self.calls[path] += 1
        if self.stack:
            self.stack[-1][2] += dt


H = HProf()


def timed(fn, name):
    def wrapper(*a, **kw):
        H.enter(name)
        try:
            return fn(*a, **kw)
        finally:
            H.exit()
    wrapper.__wrapped__ = fn
    return wrapper


class EnvProxy:
    """Forwarding proxy that times every RiichiEnv call made by the searcher."""
    __slots__ = ('_e',)

    def __init__(self, env):
        object.__setattr__(self, '_e', env)

    def _t(self, name, fn, *a):
        H.enter(name)
        try:
            return fn(*a)
        finally:
            H.exit()

    def clone(self):
        return EnvProxy(self._t('env.clone', self._e.clone))

    def step(self, acts):
        return self._t('env.step', self._e.step, acts)

    def get_observations(self):
        return self._t('env.get_observations', self._e.get_observations)

    def get_observation(self, pid):
        return self._t('env.get_observation', self._e.get_observation, pid)

    def done(self):
        return self._t('env.done', self._e.done)

    def scores(self):
        return self._t('env.scores', self._e.scores)

    @property
    def mjai_log(self):
        return self._t('env.mjai_log_get', lambda: self._e.mjai_log)

    @property
    def wall(self):
        return self._t('env.wall_get', lambda: self._e.wall)

    @wall.setter
    def wall(self, v):
        self._t('env.wall_set', setattr, self._e, 'wall', v)

    @property
    def phase(self):
        return self._t('env.phase_get', lambda: self._e.phase)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_e'), name)

    def __setattr__(self, name, value):
        self._t(f'env.{name}_set', setattr, self._e, name, value)


# ----------------------------------------------------------------------------
# Instrumentation install
# ----------------------------------------------------------------------------
_EQUIV = {'checked': 0, 'mismatch': 0, 'max_prob_diff': 0.0}


def make_instrumented_evaluate_view(sys1, n_equiv=30):
    orig = sys1.evaluate_view
    dev = sys1.device
    sync = dev.type == 'cuda'

    def evaluate_view(view, mjai_log=None):
        H.enter('sys1')
        try:
            with torch.inference_mode():
                H.enter('public_history')
                full_pub = v7_agent.public_history(mjai_log) if mjai_log is not None else None
                H.exit()
                H.enter('encode_v7')
                enc = v7_features.encode_v7(view, full_public_events=full_pub)
                H.exit()
                H.enter('tensorize_h2d')
                tiles = torch.from_numpy(enc.tiles).unsqueeze(0).to(dev)
                gstate = torch.from_numpy(enc.global_state).unsqueeze(0).to(dev)
                events = torch.from_numpy(enc.events).long().unsqueeze(0).to(dev)
                ev_mask = torch.from_numpy(enc.event_mask).unsqueeze(0).to(dev)
                acts_v1 = torch.from_numpy(enc.actions).unsqueeze(0).to(dev)
                act_mask = torch.ones((1, len(enc.actions)), dtype=torch.bool, device=dev)
                H.exit()
                H.enter('derive_actions')
                acts_v2, _ = v7_agent.derive_actions(acts_v1, act_mask, source_schema=FEATURE_V1,
                                                     target_schema=FEATURE_V2)
                H.exit()
                out = sys1.model(tiles, gstate, events, ev_mask, acts_v2, act_mask)
                H.enter('postprocess_d2h')
                logits = out['policy_logits'][0].float()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                best_slot = int(logits.argmax().item())
                if len(logits) >= 2:
                    top2 = torch.topk(logits, 2).values
                    margin = float((top2[0] - top2[1]).item())
                else:
                    margin = float('inf')
                cal = sys1.calibration
                tp = out['tenpai_logits'][0].float() / cal['T_tenpai'] + cal['b_tenpai']
                wt = out['wait_logits'][0].float() / cal['T_wait'] + cal['b_wait']
                bk = out['ron_bucket_logits'][0].float() / cal['T_ron_bucket']
                ow = out['owner_logits'][0].float() / cal['T_owner']
                rk = out['rank_logits'][0].float() / cal['T_rank']
                info = v7_agent.V7DecisionInfo(
                    chosen_index=enc.indices[best_slot], indices=enc.indices, margin=margin,
                    policy_probs=probs, tenpai_prob=tp.sigmoid().cpu().numpy(),
                    wait_prob=wt.sigmoid().cpu().numpy(),
                    ron_bucket_prob=torch.softmax(bk, dim=-1).cpu().numpy(),
                    owner_prob=torch.softmax(ow, dim=-1).cpu().numpy(),
                    rank_prob=torch.softmax(rk, dim=-1).cpu().numpy(),
                    delta_pred=float(out['delta_pred'][0].float().item()),
                )
                H.exit()
        finally:
            H.exit()
        if _EQUIV['checked'] < n_equiv:
            was = H.enabled
            H.enabled = False
            ref = orig(view, mjai_log=mjai_log)
            H.enabled = was
            _EQUIV['checked'] += 1
            d = float(np.max(np.abs(ref.policy_probs - info.policy_probs)))
            _EQUIV['max_prob_diff'] = max(_EQUIV['max_prob_diff'], d)
            if ref.chosen_index != info.chosen_index or d > 1e-5:
                _EQUIV['mismatch'] += 1
        return info
    return evaluate_view


def make_timed_forward(model, sync):
    orig_forward = model.forward

    def forward(*a, **kw):
        H.enter('model_forward')
        try:
            if sync:
                H.enter('pre_sync_wait')
                torch.cuda.synchronize()
                H.exit()
            H.enter('launch_cpu')
            out = orig_forward(*a, **kw)
            H.exit()
            if sync:
                H.enter('gpu_tail_sync')
                torch.cuda.synchronize()
                H.exit()
            return out
        finally:
            H.exit()
    return forward


_MODULE_WRAPS = [
    (v7_features, 'encode_public', 'encode_public(v6)'),
    (v7_features, 'encode_public_events_abs', 'encode_events_abs'),
    (v7_features, 'relativize_events', 'relativize_events'),
    (v7_features, 'defense_spatial_channels', 'defense_channels'),
    (v7_mibs, 'player_view', 'player_view'),
    (v7_mibs, 'sample_belief_particles', 'particle_sampling'),
    (v7_mibs, 'particle_effective_sample_size', 'particle_ess'),
    (v7_mibs, '_fast_rollout_action', 'rollout_policy'),
    (v7_mibs, '_match_candidate_in_legal', 'action_match'),
    (v7_mibs, 'encode_v7', 'encode_v7'),
    (v7_mibs, 'public_history', 'public_history'),
    (v7_mibs, 'derive_actions', 'derive_actions'),
    (v7_mibs, 'calculate_shanten', 'calculate_shanten'),
    (v7_mibs, '_hand_shape_ukeire_score', 'shape_ukeire_score'),
    (v7_mibs, '_avail_counts_from_obs', 'avail_counts'),
    (v7_mibs, '_scores_to_rank_utility', 'rank_utility'),
    (v7_mibs, '_weighted_cvar', 'weighted_cvar'),
    (v7_mibs, '_waits_for_concealed', 'waits_for_concealed'),
]


def install_instrumentation(agent):
    for mod, attr, name in _MODULE_WRAPS:
        setattr(mod, attr, timed(getattr(mod, attr), name))
    orig_build = v7_mibs.build_public_physical_env

    def build(mjai_log, pid):
        H.enter('shadow_env_rebuild')
        try:
            return EnvProxy(orig_build(mjai_log, pid))
        finally:
            H.exit()
    v7_mibs.build_public_physical_env = build

    sys1 = agent.sys1
    sys1.model.forward = make_timed_forward(sys1.model, sys1.device.type == 'cuda')
    sys1.evaluate_view = make_instrumented_evaluate_view(sys1)
    for meth, name in (('_ron_model_by_tile', 'ron_model'), ('_select_root_candidates', 'root_select'),
                       ('_opening_plan', 'opening_plan'), ('_batch_leaf_values', 'leaf_eval')):
        setattr(agent, meth, timed(getattr(agent, meth), name))
    agent.choose = timed(agent.choose, 'decision')


# ----------------------------------------------------------------------------
# Game harness
# ----------------------------------------------------------------------------
def warmup(agent, seconds):
    """Untimed CUDA/allocator/JIT warm-up on a disjoint dev seed; stats are reset afterwards."""
    if seconds <= 0:
        return
    was = H.enabled
    H.enabled = False
    run_phase('warmup', agent, seconds, seed_base=DEV_SEED_BASE + 900 * SEED_STRIDE)
    H.enabled = was
    agent.stats = v7_mibs.MIBSStats()
    agent.rng = np.random.default_rng(agent.cfg.seed)


def run_phase(label, agent, budget_s, seed_base=DEV_SEED_BASE, capture=None):
    H.reset()
    st = agent.stats
    lat = defaultdict(list)
    harness = defaultdict(float)
    n_mortal = 0
    t_end = time.perf_counter() + budget_s
    t_start = time.perf_counter()
    stop = False
    games = 0
    for i in range(1000):
        seed = seed_base + i * SEED_STRIDE
        for seat in range(4):
            game = MatchAdapter(seed)
            games += 1
            agent.reset_match(seat)
            mortal = {pid: MortalBridge(pid) for pid in range(4) if pid != seat}
            while not game.env.done():
                if time.perf_counter() >= t_end:
                    stop = True
                    break
                views = game.views()
                choices = {}
                for pid, view in views.items():
                    if pid == seat:
                        t = time.perf_counter()
                        log = game.env.mjai_log
                        harness['mjai_log_fetch_ms'] += (time.perf_counter() - t) * 1e3
                        trig0, fol0 = st.triggered, st.followup_discards
                        t = time.perf_counter()
                        choices[pid] = agent.choose(view, log)
                        dt = (time.perf_counter() - t) * 1e3
                        if len(view.candidates) <= 1:
                            cat = 'single_option'
                        elif st.followup_discards != fol0:
                            cat = 'followup'
                        elif st.triggered != trig0:
                            cat = 'triggered'
                        else:
                            cat = 'fast_path'
                        lat[cat].append(dt)
                        lat['all'].append(dt)
                    else:
                        t = time.perf_counter()
                        choices[pid] = mortal[pid].choose(view, game.env.mjai_log)
                        harness['mortal_ms'] += (time.perf_counter() - t) * 1e3
                        n_mortal += 1
                game.step(choices)
            if stop:
                break
        if stop:
            break
    wall = time.perf_counter() - t_start

    def q(xs):
        if not xs:
            return None
        a = np.asarray(xs)
        return {'n': len(a), 'mean': float(a.mean()), 'p50': float(np.percentile(a, 50)),
                'p95': float(np.percentile(a, 95)), 'p99': float(np.percentile(a, 99)), 'max': float(a.max())}

    n_dec = len(lat['all'])
    res = {
        'label': label, 'wall_sec': wall, 'games_started': games, 'decisions': n_dec,
        'latency_ms': {k: q(v) for k, v in lat.items()},
        'stats': {
            'multi_option_decisions': st.multi_option_decisions, 'triggered': st.triggered,
            'trigger_rate': st.triggered / max(1, st.multi_option_decisions), 'flips': st.flips,
            'noise_gated_flips': st.noise_gated_flips, 'sim_steps': st.sim_steps, 'leaf_evals': st.leaf_evals,
            'sim_steps_per_trigger': st.sim_steps / max(1, st.triggered),
            'leaf_evals_per_trigger': st.leaf_evals / max(1, st.triggered),
            'mean_sys1_ms': st.system1_ms / max(1, st.total_decisions - st.followup_discards),
            'mean_search_ms_per_trigger': st.search_ms / max(1, st.triggered),
            'action_match_failure_rate': st.action_match_failures / max(1, st.action_match_attempts),
        },
        'harness': {
            'mjai_log_fetch_ms_per_decision': harness['mjai_log_fetch_ms'] / max(1, n_dec),
            'mortal_ms_per_decision': harness['mortal_ms'] / max(1, n_mortal),
        },
    }
    if H.calls:
        res['profile'] = {
            p: {'calls': H.calls[p], 'incl_ms': H.incl[p], 'excl_ms': H.excl[p]}
            for p in sorted(H.incl)
        }
    return res


def print_phase(res, per='decision'):
    print(f"\n=== Phase {res['label']}: {res['decisions']} decisions in {res['wall_sec']:.1f}s ===")
    for k, v in res['latency_ms'].items():
        if v:
            print(f"  latency[{k:13s}] n={v['n']:5d} mean={v['mean']:8.2f} p50={v['p50']:8.2f} "
                  f"p95={v['p95']:8.2f} p99={v['p99']:8.2f} max={v['max']:8.2f} ms")
    s = res['stats']
    print(f"  trigger_rate={s['trigger_rate']:.1%} triggered={s['triggered']} sim_steps/trig={s['sim_steps_per_trigger']:.0f} "
          f"leaf/trig={s['leaf_evals_per_trigger']:.1f} sys1={s['mean_sys1_ms']:.2f}ms search/trig={s['mean_search_ms_per_trigger']:.1f}ms "
          f"match_fail={s['action_match_failure_rate']:.3%}")
    print(f"  harness: mjai_log fetch={res['harness']['mjai_log_fetch_ms_per_decision']:.3f} ms/dec, "
          f"Mortal={res['harness']['mortal_ms_per_decision']:.2f} ms/dec")
    prof = res.get('profile')
    if not prof:
        return
    root = prof.get('decision')
    total = root['incl_ms'] if root else 1.0
    trig = max(1, s['triggered'])
    print(f"  {'path':70s} {'calls':>8s} {'incl ms':>10s} {'excl ms':>10s} {'%dec':>6s} {'ms/trig':>8s}")
    for p, v in sorted(prof.items(), key=lambda kv: -kv[1]['incl_ms']):
        if v['incl_ms'] < 0.002 * total:
            continue
        print(f"  {p[:70]:70s} {v['calls']:8d} {v['incl_ms']:10.1f} {v['excl_ms']:10.1f} "
              f"{100 * v['incl_ms'] / total:6.1f} {v['incl_ms'] / trig:8.2f}")


# ----------------------------------------------------------------------------
# Micro-benchmarks
# ----------------------------------------------------------------------------
def capture_inputs(agent, n_sys1=64, seed_base=DEV_SEED_BASE + 500 * SEED_STRIDE):
    """Collect real System-1 single-sample inputs and one real leaf batch."""
    sys1_inputs = []
    leaf_batches = []
    orig_forward = agent.sys1.model.forward

    def grab(*a, **kw):
        B = a[0].shape[0]
        if B == 1 and len(sys1_inputs) < n_sys1:
            sys1_inputs.append(tuple(x.clone() for x in a))
        elif B > 1:
            leaf_batches.append(tuple(x.clone() for x in a))
        return orig_forward(*a, **kw)
    agent.sys1.model.forward = grab
    try:
        run_phase('capture', agent, budget_s=12.0, seed_base=seed_base)
    finally:
        agent.sys1.model.forward = orig_forward
    return sys1_inputs, leaf_batches


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    a = np.asarray(ts)
    return {'mean': float(a.mean()), 'p50': float(np.percentile(a, 50)), 'p95': float(np.percentile(a, 95))}


@torch.inference_mode()
def micro_benchmarks(model, sys1_inputs, leaf_batches):
    res = {}
    model.eval()
    from v6_policy import derive_actions

    def prep(inp):
        tiles, g, ev, em, acts, am = inp
        return tiles, g, ev, em, acts, am

    x1 = prep(sys1_inputs[-1])
    big = max(leaf_batches, key=lambda b: b[0].shape[0]) if leaf_batches else None
    res['leaf_batch_sizes_seen'] = sorted({int(b[0].shape[0]) for b in leaf_batches})[:40]
    res['leaf_batch_mean'] = float(np.mean([b[0].shape[0] for b in leaf_batches])) if leaf_batches else 0.0
    xs = {'B1': x1}
    if big is not None:
        xs[f'B{big[0].shape[0]}'] = prep(big)
    for name, x in xs.items():
        for prec in ('fp32', 'bf16', 'fp16'):
            if prec == 'fp32':
                fn = (lambda x=x: model(*x))
            else:
                dt = torch.bfloat16 if prec == 'bf16' else torch.float16

                def fn(x=x, dt=dt):
                    with torch.autocast('cuda', dtype=dt):
                        return model(*x)
            try:
                res[f'{name}_{prec}_ms'] = bench(fn)
            except Exception as e:  # noqa: BLE001
                res[f'{name}_{prec}_ms'] = f'ERROR {type(e).__name__}: {e}'
    # Numerical agreement of reduced precision vs fp32 on real System-1 inputs
    for prec, dt in (('bf16', torch.bfloat16), ('fp16', torch.float16)):
        agree = 0
        max_d = 0.0
        max_dd = 0.0
        for inp in sys1_inputs:
            ref = model(*inp)
            with torch.autocast('cuda', dtype=dt):
                out = model(*inp)
            pr = torch.softmax(ref['policy_logits'][0].float(), -1)
            po = torch.softmax(out['policy_logits'][0].float(), -1)
            agree += int(pr.argmax() == po.argmax())
            max_d = max(max_d, float((pr - po).abs().max()))
            max_dd = max(max_dd, float((ref['delta_pred'].float() - out['delta_pred'].float()).abs().max()))
        res[f'{prec}_vs_fp32'] = {'n': len(sys1_inputs), 'argmax_agree': agree / max(1, len(sys1_inputs)),
                                  'max_abs_prob_diff': max_d, 'max_abs_delta_pred_diff': max_dd}
    # Kernel count & CPU-vs-GPU time for one B=1 forward
    try:
        from torch.profiler import ProfilerActivity, profile
        model(*x1)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            model(*x1)
            torch.cuda.synchronize()
        evs = prof.events()
        kernels = [e for e in evs if getattr(e, 'device_type', None) is not None
                   and 'CUDA' in str(e.device_type) and e.name and not e.name.startswith('cuda')]
        gpu_us = sum(getattr(e, 'device_time', getattr(e, 'cuda_time', 0.0)) for e in kernels)
        syncs = [e for e in evs if e.name in ('cudaStreamSynchronize', 'cudaDeviceSynchronize', 'aten::item',
                                              'aten::_local_scalar_dense', 'cudaMemcpyAsync')]
        res['B1_kernel_launches'] = len(kernels)
        res['B1_gpu_busy_ms'] = gpu_us / 1e3
        res['B1_sync_points'] = {n: sum(1 for e in syncs if e.name == n) for n in sorted({e.name for e in syncs})}
    except Exception as e:  # noqa: BLE001
        res['B1_kernel_launches'] = f'ERROR {type(e).__name__}: {e}'
    # CUDA graph capture feasibility (static B=1 shapes)
    try:
        static = tuple(t.clone() for t in x1)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                model(*static)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            model(*static)
        res['B1_cuda_graph'] = {'capture': 'ok', 'replay_ms': bench(lambda: g.replay())}
    except Exception as e:  # noqa: BLE001
        res['B1_cuda_graph'] = {'capture': f'FAILED {type(e).__name__}: {str(e)[:200]}'}
    try:
        import onnxruntime as ort
        res['onnxruntime'] = {'version': ort.__version__, 'providers': ort.get_available_providers()}
    except Exception as e:  # noqa: BLE001
        res['onnxruntime'] = f'unavailable: {e}'
    import importlib.util as iu
    res['triton_available'] = iu.find_spec('triton') is not None
    res['params_M'] = sum(p.numel() for p in model.parameters()) / 1e6
    return res


def gpu_snapshot():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,clocks.sm,pstate',
                              '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f'unavailable: {e}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'))
    p.add_argument('--seconds', type=float, default=30.0, help='Wall budget per game phase')
    p.add_argument('--output', type=Path, default=Path('v8_runs/profile_baseline'))
    p.add_argument('--phases', type=str, default='A0,C0,A,B,D')
    p.add_argument('--warmup-seconds', type=float, default=4.0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # parity with evaluate_v7_pareto.py
    phases = [x.strip() for x in args.phases.split(',')]
    report = {'checkpoint': str(args.checkpoint.resolve()), 'seconds_per_phase': args.seconds,
              'seed_base': DEV_SEED_BASE, 'torch': torch.__version__,
              'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
              'gpu_before': gpu_snapshot(), 'phases': {}}
    print('GPU before:', report['gpu_before'], flush=True)

    for ph in ('A0', 'C0'):
        if ph in phases:
            mode = 'mibs' if ph == 'A0' else 'always'
            agent = V7MIBSAgent(args.checkpoint, config=MIBSConfig(mode=mode))
            warmup(agent, args.warmup_seconds)
            res = run_phase(ph, agent, args.seconds)
            report['phases'][ph] = res
            print_phase(res)
            del agent
            torch.cuda.empty_cache()

    instrumented = [ph for ph in ('A', 'B') if ph in phases]
    if instrumented:
        for ph in instrumented:
            mode = 'mibs' if ph == 'A' else 'always'
            agent = V7MIBSAgent(args.checkpoint, config=MIBSConfig(mode=mode))
            if not getattr(v7_mibs.build_public_physical_env, '_v8_wrapped', False):
                install_instrumentation(agent)
                v7_mibs.build_public_physical_env._v8_wrapped = True
            else:
                sys1 = agent.sys1
                sys1.model.forward = make_timed_forward(sys1.model, sys1.device.type == 'cuda')
                sys1.evaluate_view = make_instrumented_evaluate_view(sys1)
                for meth, name in (('_ron_model_by_tile', 'ron_model'), ('_select_root_candidates', 'root_select'),
                                   ('_opening_plan', 'opening_plan'), ('_batch_leaf_values', 'leaf_eval')):
                    setattr(agent, meth, timed(getattr(agent, meth), name))
                agent.choose = timed(agent.choose, 'decision')
            warmup(agent, args.warmup_seconds)
            H.enabled = True
            res = run_phase(ph, agent, args.seconds)
            H.enabled = False
            res['sys1_equivalence_check'] = dict(_EQUIV)
            report['phases'][ph] = res
            print_phase(res)
            del agent
            torch.cuda.empty_cache()

    if 'D' in phases and torch.cuda.is_available():
        H.enabled = False
        agent = V7MIBSAgent(args.checkpoint, config=MIBSConfig(mode='always'))
        sys1_inputs, leaf_batches = capture_inputs(agent)
        res = micro_benchmarks(agent.sys1.model, sys1_inputs, leaf_batches)
        report['phases']['D'] = res
        print('\n=== Phase D: model micro-benchmarks ===')
        print(json.dumps(res, indent=2))

    report['gpu_after'] = gpu_snapshot()
    print('GPU after:', report['gpu_after'], flush=True)
    out = args.output / 'profile_report.json'
    out.write_text(json.dumps(report, indent=2), encoding='utf8')
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
