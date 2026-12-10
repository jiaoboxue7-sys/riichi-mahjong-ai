"""Phase 1 only: paired B=1 decision latency on development public states."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from env_adapter import MatchAdapter
from v7_agent import V7System1Agent
from v8_fast_inference import V8FastDualStreamRunner, V8FastSystem1Agent

FIELDS = ('policy_probs', 'tenpai_prob', 'wait_prob', 'ron_bucket_prob', 'owner_prob', 'rank_prob', 'delta_pred')
KEEP = frozenset(('start_kyoku', 'tsumo', 'dahai', 'reach', 'reach_accepted', 'chi', 'pon',
                  'daiminkan', 'ankan', 'kakan', 'dora'))
DEV = 720_000_000
STRIDE = 104_729


def public_log_prefix(raw):
    # Keep positions of ignored events, but never read or retain their payloads.
    out = []
    for event in raw:
        kind = event.get('type')
        v = {'type': kind}
        if kind in KEEP:
            for key in ('actor', 'target', 'tsumogiri'):
                if key in event:
                    v[key] = event[key]
            if kind in ('start_kyoku', 'dora'):
                v['dora_marker'] = event.get('dora_marker')
            elif kind not in ('tsumo', 'reach', 'reach_accepted'):
                v['pai'] = event.get('pai')
        out.append(v)
    return out


def fixture(n):
    samples = []
    seed_seats = Counter()
    for idx in range(4):
        seed = DEV + idx * STRIDE
        quota = (n + 3 - idx) // 4
        g = MatchAdapter(seed)
        rng = np.random.default_rng(seed)
        used = 0
        ticks = 0
        while not g.env.done() and used < quota and ticks < 1000:
            views = g.views()
            # Save ordinary legal decisions, with sampled single actions as well;
            # only the current public prefix is given to every benchmark variant.
            if ticks % 3 == 0:
                prefix = public_log_prefix(g.env.mjai_log)
                for pid, v in sorted(views.items()):
                    if used >= quota:
                        break
                    samples.append((v, prefix, seed, ticks))
                    seed_seats[f'{seed}:{pid}'] += 1
                    used += 1
            decisions = {}
            for pid, v in views.items():
                cs = v.candidates
                wins = [i for i, c in enumerate(cs) if c.kind in ('ron', 'tsumo')]
                discards = [i for i, c in enumerate(cs) if c.kind == 'discard']
                passes = [i for i, c in enumerate(cs) if c.kind == 'pass']
                if wins:
                    decisions[pid] = wins[0]
                elif discards:
                    decisions[pid] = int(rng.choice(discards))
                elif passes:
                    decisions[pid] = passes[0]
                else:
                    decisions[pid] = 0
            g.step(decisions)
            ticks += 1
    if len(samples) != n:
        raise RuntimeError(f'Expected {n} public states; collected {len(samples)}')
    return samples, dict(seed_seats)


def q(values):
    a = np.asarray(values, dtype=float)
    return {'n': len(a), 'mean': float(a.mean()), **{f'p{p}': float(np.percentile(a, p)) for p in (50, 95, 99)}}


def timing(fn):
    t = time.perf_counter()
    output = fn()
    return (time.perf_counter() - t) * 1000.0, output


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def scores(infos, base, candidate_counts):
    ds = {f: [] for f in FIELDS}
    disagreements = []
    legal_index_mismatches = 0
    illegal = 0
    for i, (a, b) in enumerate(zip(infos, base)):
        legal_index_mismatches += int(tuple(a.indices) != tuple(b.indices))
        illegal += int(a.chosen_index not in b.indices or not 0 <= a.chosen_index < candidate_counts[i])
        if a.chosen_index != b.chosen_index:
            disagreements.append({'state_index': i, 'reference_margin': float(b.margin),
                                  'candidate_margin': float(a.margin), 'candidates': candidate_counts[i]})
        for f in FIELDS:
            delta = np.abs(np.asarray(getattr(a, f), dtype=float) - np.asarray(getattr(b, f), dtype=float))
            if not np.isfinite(delta).all():
                raise RuntimeError(f'Nonfinite {f} on state {i}')
            ds[f].append(delta.reshape(-1))
    return {'states': len(infos), 'action_agreement': len(infos) - len(disagreements),
            'candidate_index_mismatch': legal_index_mismatches, 'illegal_action': illegal,
            'disagreements': disagreements, 'drift': {f: {
                'mae': float(np.concatenate(v).mean()), 'max_abs': float(np.concatenate(v).max())
            } for f, v in ds.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--states', type=int, default=256)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--no-packed', action='store_true', help='Omit optional packed input candidate.')
    args = p.parse_args()
    if not 32 <= args.states <= 512 or not 1 <= args.repeats <= 5:
        p.error('reproducible engineering bounds: 32-512 states, 1-5 repeats')
    if not args.checkpoint.is_file():
        p.error(f'Missing checkpoint: {args.checkpoint}')
    if args.output.exists():
        p.error(f'Choose a fresh --output; refusing to overwrite {args.output}')
    is_cuda = args.device == 'cuda'
    if is_cuda and not torch.cuda.is_available():
        p.error('CUDA requested but not available, refusing to silently use CPU')
    torch.set_num_threads(1)
    f, by_seat = fixture(args.states)
    ns = [len(v.candidates) for v, _, _, _ in f]
    report = {'status': 'engineering benchmark, not formal game evaluation',
              'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha(args.checkpoint),
              'calibration_sha256': sha(args.checkpoint.with_suffix('.calibration.json'))
                  if args.checkpoint.with_suffix('.calibration.json').is_file() else None,
              'runtime_sha256': sha(Path('v8_fast_inference.py')), 'states': len(f),
              'seats_by_seed': by_seat, 'candidate_counts': dict(Counter(ns)), 'repeats': args.repeats,
              'pytorch': torch.__version__, 'cuda': torch.version.cuda, 'python': platform.python_version(),
              'cpu': os.getenv('V8_PROFILE_CPU', platform.processor()), 'device': args.device,
              'gpu': torch.cuda.get_device_name(0) if is_cuda else None,
              'timing': 'CPU wall around actual evaluate_view B=1 incl final output wait; no explicit per-call synchronization; fixture collection/cold excluded; interleaved variant order; 24 warm calls per variant', 'variants': {}}

    names = ['v7_eager_fp32', 'v8_eager_fp32', 'v8_graph_fp32', 'v8_graph_fp16']
    if not args.no_packed:
        names.append('v8_slab_graph_fp16')
    agents = {}
    cap_times = {}
    original_capture = V8FastDualStreamRunner._init_b1_graph
    for name in names:
        captured = []
        def timed_capture(self):
            if is_cuda:
                torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                return original_capture(self)
            finally:
                if is_cuda:
                    torch.cuda.synchronize()
                captured.append((time.perf_counter() - t) * 1000)
        V8FastDualStreamRunner._init_b1_graph = timed_capture
        try:
            ctor = (lambda: V7System1Agent(args.checkpoint, device=args.device)) if name == 'v7_eager_fp32' else (
                lambda: V8FastSystem1Agent(
                    args.checkpoint, device=args.device, precision='fp16' if 'fp16' in name else 'fp32',
                    use_cuda_graph='graph' in name, packed_system1_io='slab' in name))
            cold, a = timing(ctor)
        finally:
            V8FastDualStreamRunner._init_b1_graph = original_capture
        v, log, _, _ = f[0]
        first, _ = timing(lambda: a.evaluate_view(v, log))
        for v, log, _, _ in f[:24]:
            a.evaluate_view(v, log)
        agents[name] = a
        cap_times[name] = (cold, captured[0] if captured else None, first)
        print('WARMED', name, 'ctor/graph/first ms', cap_times[name], flush=True)

    def hits(a):
        if not hasattr(a, 'runner'):
            return {}
        r = a.runner
        return {'graph_hits': r.b1_graph_hits, 'eager_calls': r.b1_eager_calls, 'action_cap_misses': r.b1_action_cap_misses}
    initial = {name: hits(a) for name, a in agents.items()}
    ms = {name: [] for name in names}
    outs = {name: [] for name in names}
    for rep in range(args.repeats):
        for a in agents.values():
            if hasattr(a, 'reset_cache'):
                a.reset_cache()
        for k, (view, log, _, _) in enumerate(f):
            offset = (rep + k) % len(names)
            for name in names[offset:] + names[:offset]:
                dt, info = timing(lambda: agents[name].evaluate_view(view, log))
                ms[name].append(dt)
                if rep == 0:
                    outs[name].append(info)
        print('REPEAT_FINISHED', rep + 1, flush=True)
    ref = outs['v7_eager_fp32']
    for name in names:
        cold, cap, first = cap_times[name]
        a = agents[name]
        route = {k: v - initial[name][k] for k, v in hits(a).items()}
        if hasattr(a, 'runner'):
            route.update(status=a.runner.b1_graph_status, error=a.runner.b1_graph_error)
        else:
            route['status'] = 'eager'
        report['variants'][name] = {'cold_constructor_ms': cold, 'graph_capture_ms': cap, 'first_call_ms': first,
          'route': route, 'latency_ms': q(ms[name]), 'raw_ms': ms[name], 'versus_v7': scores(outs[name], ref, ns)}
    if 'v8_slab_graph_fp16' in agents:
        report['packed_vs_reference_fp16'] = scores(outs['v8_slab_graph_fp16'], outs['v8_graph_fp16'], ns)
        ptime = np.asarray(ms['v8_slab_graph_fp16']); btime = np.asarray(ms['v8_graph_fp16'])
        report['packed_minus_reference_ms'] = q(ptime-btime)
    # Explicit real multi-action cap miss, separate from benchmark results.
    graph_agent = agents['v8_graph_fp16']
    if graph_agent.runner.b1_graph_status == 'captured':
        idx = next(i for i, num in enumerate(ns) if num > 1)
        v, log, _, _ = f[idx]
        g = V8FastDualStreamRunner(graph_agent.model, graph_agent.calibration, graph_agent.device,
                                 use_cuda_graph=True, precision='fp16', action_cap=1)
        prepared = graph_agent.encode_view(v, log)
        actual = g.infer_system1(prepared)
        oracle = graph_agent.evaluate_view(v, log)
        padded_logits = graph_agent.runner._s_out[0, ns[idx]:graph_agent.runner.action_cap]
        report['oversize_fallback_check'] = {'candidate_count': ns[idx], 'cap': 1,
                    'capture_status': g.b1_graph_status, 'eager_calls': g.b1_eager_calls,
                    'action_cap_misses': g.b1_action_cap_misses,
                    'matches_normal_graph_action': actual.chosen_index == oracle.chosen_index,
                    'normal_graph_padding_masked': bool(torch.isneginf(padded_logits).all().item())}

        # Fault injection tests the observable error route, without claiming the driver did fail.
        class CannotCapture(V8FastDualStreamRunner):
            def _init_b1_graph(self):
                raise RuntimeError('fixture: CUDA graph capture is not supported')
        fallback = CannotCapture(graph_agent.model, graph_agent.calibration, graph_agent.device,
                                 precision='fp16')
        b = fallback.infer_system1(prepared)
        report['injected_capture_failure_check'] = {'status': fallback.b1_graph_status,
            'reported_error': fallback.b1_graph_error, 'eager_calls': fallback.b1_eager_calls,
            'matches_normal_graph_action': b.chosen_index == oracle.chosen_index}
    if any(v['versus_v7']['candidate_index_mismatch'] or v['versus_v7']['illegal_action']
           for v in report['variants'].values()):
        raise RuntimeError('Candidate mapping/legality gate failed')
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output/'phase1_paired_report.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    compact = {k: {x:y for x,y in v.items() if x!='raw_ms'} for k,v in report['variants'].items()}
    print('RESULT',json.dumps({'variants': compact, 'packed_vs_reference_fp16':report.get('packed_vs_reference_fp16'),
         'packed_minus_reference_ms':report.get('packed_minus_reference_ms'),
         'overflow':report.get('oversize_fallback_check'),'capture_fallback':report.get('injected_capture_failure_check'),
         'states': len(f), 'report': str(out.resolve())}),flush=True)


if __name__ == '__main__':
    main()
