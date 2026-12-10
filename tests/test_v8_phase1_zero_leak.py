"""Phase 1 data-boundary gate: exact equality within each chosen backend.

Examples:
  python -B tests/test_v8_phase1_zero_leak.py
  python -B tests/test_v8_phase1_zero_leak.py --device cuda --precision fp16

This is a bounded System-1 regression, not a benchmark or a whole-game evaluation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import fields
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env_adapter import MatchAdapter, player_view, public_history, validate_state
from riichienv.convert import tid_to_mjai
from v7_agent import V7System1Agent
from v7_features import encode_v7
from v8_fast_inference import V8FastSystem1Agent

FULL = ROOT / "v7_runs" / "full_5000g_aug6x" / "best.pt"
SEEDS = (720000000, 720104729, 720209458)
STEPS = (0, 10)


class ForbiddenRead(AssertionError):
    """A test-only observer boundary violation."""


class TrappedEvent(dict):
    """Log event whose forbidden field reads, probes, and whole-value walks fail."""

    def __init__(self, payload, observer):
        super().__init__(payload)
        self.blocked = {"tehais", "wall", "ura_markers"}
        if payload.get("type") == "tsumo" and payload.get("actor") != observer:
            self.blocked.add("pai")

    def check_key(self, key):
        if key in self.blocked:
            raise ForbiddenRead(f"Read of private MJAI key: {key}")

    def __getitem__(self, key):
        self.check_key(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.check_key(key)
        return super().get(key, default)

    def __contains__(self, key):
        self.check_key(key)
        return super().__contains__(key)

    def __iter__(self):
        raise ForbiddenRead("Raw MJAI iteration; use explicit public whitelist")

    def keys(self):
        raise ForbiddenRead("Raw MJAI keys() walk; use explicit public whitelist")

    def items(self):
        raise ForbiddenRead("Raw MJAI items() walk; use explicit public whitelist")

    def values(self):
        raise ForbiddenRead("Raw MJAI values() walk; use explicit public whitelist")

    def copy(self):
        raise ForbiddenRead("Raw MJAI copy(); use explicit public whitelist")


def bit_equal(a, b, label):
    assert type(a) is type(b), (label, type(a), type(b))
    assert [f.name for f in fields(a)] == [f.name for f in fields(b)]
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype and x.shape == y.shape, (label, f.name, x.shape, y.shape)
            assert x.tobytes() == y.tobytes(), (label, f.name, "non-bitwise")
        elif isinstance(x, (float, np.floating)):
            assert struct.pack(">d", x) == struct.pack(">d", y), (label, f.name, x, y)
        else:
            assert x == y, (label, f.name, x, y)


def make_world(game, observer, variant):
    """Swap actual physical tiles in a cloned backend; never pass env to agent."""
    original = game.env
    env = original.clone()
    original_hands = [list(hand) for hand in original.hands]
    wall = list(original.wall)
    indicators = set(original.dora_indicators)
    original_ura = tuple(original._get_ura_markers())
    assert len(wall) >= 24 and original_ura
    if "hands" in variant:
        seats = [i for i in range(4) if i != observer]
        hands = [h[:] for h in original_hands]
        for i, seat in enumerate(seats):
            hands[seat][0] = original_hands[seats[(i + 1) % len(seats)]][0]
        env.hands = hands
        assert all(list(env.hands[p]) != original_hands[p] for p in seats)
    assert list(env.hands[observer]) == original_hands[observer]
    if "future" in variant:
        assert not any(t in indicators for t in wall[-2:])
        wall[-2], wall[-1] = wall[-1], wall[-2]
        assert wall[-1] != original.wall[-1]
    if "ura" in variant:
        # Pinned backend's first ura slot follows its exposed dora indicator.
        assert wall[4] in indicators and wall[5] not in indicators
        alternative = next(i for i in range(6, 14) if wall[i] not in indicators and wall[i] // 4 != wall[5] // 4)
        wall[5], wall[alternative] = wall[alternative], wall[5]
    env.wall = wall
    assert tuple(env.dora_indicators) == tuple(original.dora_indicators)
    assert (tuple(env._get_ura_markers()) != original_ura) == ("ura" in variant)
    if "future" not in variant:
        assert list(env.wall)[14:] == list(original.wall)[14:]
    validate_state(env, game.total_points)
    return env


def decorate_log(game, env, observer, variant):
    """Inject the hidden-world differences into raw MJAI; public meaning stays fixed."""
    raw = deepcopy(game.env.mjai_log)
    start = next(e for e in reversed(raw) if e["type"] == "start_kyoku")
    if "hands" in variant:
        for p in range(4):
            if p != observer:
                start["tehais"][p] = [tid_to_mjai(t) for t in env.hands[p]]
        for event in raw:
            if event["type"] == "tsumo" and event.get("actor") != observer:
                event["pai"] = "P" if event.get("pai") != "P" else "F"
    start["wall"] = list(env.wall)
    start["ura_markers"] = list(env._get_ura_markers())
    assert public_history(raw) == public_history(game.env.mjai_log)
    return raw, [TrappedEvent(e, observer) for e in raw]


def assert_decision(info, view, enc):
    assert 0 <= info.chosen_index < len(view.candidates)
    assert info.chosen_index in info.indices
    assert info.indices == enc.indices
    assert enc.actions.shape[0] == len(info.indices) == len(info.policy_probs)
    assert enc.event_mask.dtype == np.dtype("bool") and enc.event_mask.shape == (len(enc.events),)
    assert np.isfinite(info.policy_probs).all()
    np.testing.assert_allclose(info.policy_probs.sum(), 1.0, rtol=0.0, atol=1e-6)


def negative_control(trapped, baseline_raw, swapped_raw, observer):
    """An intentionally leaky read would detect a change and is trapped."""
    start = next(e for e in reversed(trapped) if e["type"] == "start_kyoku")
    raw0 = next(e for e in reversed(baseline_raw) if e["type"] == "start_kyoku")
    raw1 = next(e for e in reversed(swapped_raw) if e["type"] == "start_kyoku")
    seat = (observer + 1) % 4
    probes = ((start, "tehais"), (start, "wall"), (start, "ura_markers"))
    assert raw0["tehais"][seat] != raw1["tehais"][seat]
    assert raw0["wall"] != raw1["wall"]
    assert raw0["ura_markers"] != raw1["ura_markers"]
    draws = [e for e in trapped if e["type"] == "tsumo" and e.get("actor") != observer]
    if draws:
        probes += ((draws[0], "pai"),)
    for event, key in probes:
        for read in (event.get, event.__getitem__, event.__contains__):
            try:
                read(key)
            except ForbiddenRead:
                pass
            else:
                raise AssertionError(f"Negative control did not reject {key}")
    return len(probes) * 3


def close_to_reference(ref, info, precision):
    tol = 1e-4 if precision == "fp32" else (5e-3 if precision == "fp16" else 1e-2)
    error = 0.0
    assert ref.indices == info.indices
    for key in ("policy_probs", "tenpai_prob", "wait_prob", "ron_bucket_prob", "owner_prob", "rank_prob"):
        a, b = getattr(ref, key), getattr(info, key)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=tol, err_msg=key)
        error = max(error, float(np.max(np.abs(a - b))))
    if precision == "fp32":
        assert ref.chosen_index == info.chosen_index
    return error, int(ref.chosen_index == info.chosen_index)


def same_state_gate(agent, ref, precision):
    counts = dict(states=0, interventions=0, probes=0, agree=0, max_diff=0.0)
    for seed in SEEDS:
        agent.reset_cache()
        game = MatchAdapter(seed)
        for step in range(max(STEPS) + 1):
            views = game.views()
            if step in STEPS:
                # Only use a state with real, multiple legal alternatives.
                observer = next(p for p, v in views.items() if len(v.candidates) > 1)
                original_view = player_view(game.env.get_observation(observer))
                clean, raw = decorate_log(game, game.env, observer, ())
                baseline = agent.evaluate_view(original_view, raw)
                base_features = agent.last_encoded
                bit_equal(base_features,
                          encode_v7(original_view, full_public_events=public_history(clean)),
                          "legacy public encoder")
                assert_decision(baseline, original_view, base_features)
                error, agree = close_to_reference(ref.evaluate_view(original_view, mjai_log=clean),
                                                  baseline, precision)
                counts["max_diff"] = max(counts["max_diff"], error)
                counts["agree"] += agree
                counts["states"] += 1
                for variant in (("hands",), ("future",), ("ura",), ("hands", "future", "ura")):
                    world = make_world(game, observer, variant)
                    view = player_view(world.get_observation(observer))
                    assert view == original_view, (seed, step, observer, variant, "public view or legality changed")
                    changed, poison = decorate_log(game, world, observer, variant)
                    if len(variant) == 3:
                        counts["probes"] += negative_control(poison, clean, changed, observer)
                    result = agent.evaluate_view(view, poison)
                    bit_equal(base_features, agent.last_encoded, (seed, step, variant, "features"))
                    bit_equal(baseline, result, (seed, step, variant, "outputs"))
                    assert_decision(result, view, agent.last_encoded)
                    assert agent.choose(view, mjai_log=poison) == baseline.chosen_index
                    counts["interventions"] += 1
                # Reset so hidden swaps cannot pass solely by hitting a prefilled cache.
                agent.reset_cache()
                bit_equal(baseline, agent.evaluate_view(view, poison), (seed, step, "cold poison"))
                bit_equal(base_features, agent.last_encoded, (seed, step, "cold poison features"))
            if step < max(STEPS):
                game.step({p: 0 for p in views})
    # Tight state-level FP32 alignment is compulsory. Mixed precision agreement
    # count is descriptive for this small fixture; its probability error is gated above.
    if precision == "fp32":
        assert counts["agree"] == counts["states"]
    return counts


def public_cache_gate(agent):
    """Verify changed public content cannot be swallowed by a hot cache."""
    game = MatchAdapter(SEEDS[0])
    agent.reset_cache()
    pref = None
    appended = 0
    for _ in range(28):
        view = next(iter(game.views().values()))
        log = deepcopy(game.env.mjai_log)
        if pref is not None and len(pref) < len(log):
            assert pref == log[:len(pref)]
            appended += 1
        hot = agent.evaluate_view(view, log)
        feat = agent.last_encoded
        bit_equal(hot, agent.evaluate_view(view, log), "warm cache hit")
        bit_equal(feat, agent.last_encoded, "warm cache features")
        bit_equal(feat, encode_v7(view, full_public_events=public_history(log)), "growing-log features")
        pref = log
        game.step({p: 0 for p in game.views()})
    assert appended >= 20
    mid = next(i for i in range(1, len(log) - 1) if log[i]["type"] == "dahai")
    changed = deepcopy(log)
    changed[mid]["tsumogiri"] = not bool(changed[mid]["tsumogiri"])
    assert len(changed) == len(log) and changed[0] == log[0] and changed[-1] == log[-1]
    normal = agent.evaluate_view(view, log)
    feat_normal = agent.last_encoded
    modified = agent.evaluate_view(view, changed)
    feat_modified = agent.last_encoded
    assert feat_normal.events.tobytes() != feat_modified.events.tobytes(), "changed public prefix was ignored"
    bit_equal(feat_modified, encode_v7(view, full_public_events=public_history(changed)), "changed-prefix features")
    agent.reset_cache()
    bit_equal(modified, agent.evaluate_view(view, changed), "changed-prefix cold/warm")
    bit_equal(feat_modified, agent.last_encoded, "changed-prefix cold/warm features")
    bit_equal(normal, agent.evaluate_view(view, log), "restored branch")
    turns = 0
    original_starts = sum(e["type"] == "start_kyoku" for e in log)
    while not game.env.done() and turns < 180:
        views = game.views()
        next_log = deepcopy(game.env.mjai_log)
        v = next(iter(views.values()))
        if sum(e["type"] == "start_kyoku" for e in next_log) > original_starts:
            new_result = agent.evaluate_view(v, next_log)
            new_feat = agent.last_encoded
            bit_equal(new_feat, encode_v7(v, full_public_events=public_history(next_log)), "new round features")
            agent.reset_cache()
            bit_equal(new_result, agent.evaluate_view(v, next_log), "new round cold/warm")
            return dict(append_checks=appended, same_length_changed_prefix=1, new_round=1)
        game.step({p: 0 for p in views})
        turns += 1
    raise AssertionError("Fixture never exercised new-round cache rollover")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=FULL)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--eager", action="store_true", help="Disable the default CUDA Graph path.")
    p.add_argument("--packed-io", action="store_true", help="Exercise the optional packed System-1 CUDA Graph I/O.")
    args = p.parse_args()
    assert args.checkpoint.is_file(), f"An existing checkpoint is required: {args.checkpoint}"
    assert args.device == "cuda" or args.precision == "fp32", "CPU uses FP32 only"
    assert not args.packed_io or (args.device == "cuda" and not args.eager), "--packed-io requires CUDA Graphs"
    if args.device == "cuda":
        # A process-local setting for deterministic cuBLAS in this test only.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        assert torch.cuda.is_available(), "CUDA required for this backend"
        if args.precision == "bf16":
            assert torch.cuda.is_bf16_supported(), "CUDA BF16 not supported"
    torch.set_num_threads(1)
    torch.manual_seed(720000000)
    torch.use_deterministic_algorithms(True)
    ref = V7System1Agent(args.checkpoint, device=args.device)
    agent = V8FastSystem1Agent(args.checkpoint, device=args.device, precision=args.precision,
                              use_cuda_graph=not args.eager, packed_system1_io=args.packed_io)
    counts = same_state_gate(agent, ref, args.precision)
    cache = public_cache_gate(agent)
    runner = agent.runner
    expected_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.precision]
    assert runner.precision == args.precision and runner.amp_dtype == expected_dtype
    assert runner.packed_system1_io == args.packed_io
    if args.device == "cuda" and not args.eager:
        assert runner.b1_graph_status == "captured", runner.b1_graph_error
        assert runner.b1_graph_hits > 0 and runner.b1_eager_calls == 0, (
            runner.b1_graph_hits, runner.b1_eager_calls, runner.b1_action_cap_misses
        )
    else:
        assert runner.b1_graph_hits == 0 and runner.b1_eager_calls > 0
    print(f"PASS Phase 1 {args.device}/{args.precision}, graph_status={runner.b1_graph_status}, packed_io={args.packed_io}, "
          f"graph_hits={runner.b1_graph_hits}, eager_calls={runner.b1_eager_calls}, cap_misses={runner.b1_action_cap_misses}")
    print(f"states={counts['states']} interventions={counts['interventions']} blocked_private_probes={counts['probes']} "
          f"FP32_action_agreement={counts['agree']}/{counts['states']} max_probability_diff={counts['max_diff']:.9g}")
    print(f"append_checks={cache['append_checks']} same_length_changed_prefix=1 new_round=1")


if __name__ == "__main__":
    main()
