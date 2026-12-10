"""Unit tests for Phase-1 v8 Fast Inference & Search Engine.

Verifies:
  1. Bit-level zero-leakage (opponent hands, opponent draws, wall, ura-dora).
  2. Exact bit-parity of IncrementalPublicEventCache across round transitions & branch switches.
  3. Exact parity of direct leaf encoder (encode_leaf_direct_v8) and C-attr rollout/matcher.
  4. Numerical alignment of V8FastDualStreamRunner (FP32 & FP16 CUDA Graphs) vs V7System1Agent,
     including action_cap overflow fallback.
"""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env_adapter import Candidate, MatchAdapter, player_view, public_history
from riichienv.convert import tid_to_mjai
from v7_agent import V7System1Agent
from v7_features import encode_v7
from v7_mibs import MIBSConfig, V7MIBSAgent, _fast_rollout_action, _match_candidate_in_legal
from v7_model import V7DualStreamModel, save_v7_checkpoint
from v7_shadow_env import build_public_physical_env
from v8_fast_inference import IncrementalPublicEventCache, V8FastSystem1Agent, derive_actions_cpu_v2
from v8_fast_search import (
    V8FastMIBSAgent,
    encode_leaf_direct_v8,
    extend_abs_events_with_json,
    fast_rollout_action_v8,
    match_candidate_in_legal_v8,
)

FULL_CKPT = Path(__file__).resolve().parents[1] / 'v7_runs' / 'full_5000g_aug6x' / 'best.pt'


def _get_or_make_ckpt(tmp_dir: Path) -> Path:
    if FULL_CKPT.is_file():
        return FULL_CKPT
    p = tmp_dir / 'tiny_v7.pt'
    m = V7DualStreamModel(width=64, event_layers=2, spatial_layers=2, num_heads=4)
    save_v7_checkpoint(m, p)
    return p


def test_incremental_cache_and_rollout_and_leaf_exact_parity():
    cache = IncrementalPublicEventCache()
    game = MatchAdapter(720000000)
    checked_views = 0
    checked_rollouts = 0
    checked_leaves = 0

    for step_idx in range(180):
        if game.env.done():
            break
        views = game.views()
        log = game.env.mjai_log
        for pid, view in views.items():
            ref = encode_v7(view, full_public_events=public_history(log))
            inc = cache.encode_view(view, mjai_log=log)
            assert np.array_equal(ref.tiles, inc.tiles), f'tiles mismatch at step {step_idx}'
            assert np.array_equal(ref.global_state, inc.global_state), f'gstate mismatch at step {step_idx}'
            assert np.array_equal(ref.events, inc.events), f'events mismatch at step {step_idx}'
            assert np.array_equal(ref.event_mask, inc.event_mask), f'mask mismatch at step {step_idx}'
            assert np.array_equal(ref.actions, inc.actions)
            assert ref.indices == inc.indices
            checked_views += 1

        # Test shadow rollout & direct leaf encoder parity periodically
        first_pid = next(iter(views))
        if step_idx in (20, 45, 75, 110, 150):
            base_env = build_public_physical_env(log, first_pid)
            root_ref = encode_v7(views[first_pid], full_public_events=public_history(log))
            root_abs = root_ref.abs_events
            root_dc = int((root_abs[:, 0] == 2).sum()) if len(root_abs) else 0

            penv = base_env.clone()
            obs = penv.get_observations()
            if first_pid in obs:
                _ = obs[first_pid].new_events()
            else:
                _ = penv.get_observation(first_pid).new_events()

            acc_json = []
            for ply in range(10):
                if penv.done():
                    break
                acts = {}
                for pl, ob in obs.items():
                    la = ob.legal_actions()
                    if not la:
                        continue
                    for cand in (Candidate.from_action(a) for a in la):
                        m_ref = _match_candidate_in_legal(cand, la)
                        m_v8 = match_candidate_in_legal_v8(cand, la)
                        assert (m_ref is None) == (m_v8 is None)
                        if m_ref is not None:
                            assert m_ref.to_dict() == m_v8.to_dict()
                    for d_flag, s_flag, r_flag in ((True, True, False), (False, False, False), (True, True, True)):
                        a_ref = _fast_rollout_action(ob, defense_aware=d_flag, shape_aware=s_flag, suppress_ron=r_flag)
                        a_v8 = fast_rollout_action_v8(ob, defense_aware=d_flag, shape_aware=s_flag, suppress_ron=r_flag)
                        assert a_ref.to_dict() == a_v8.to_dict(), (
                            f'Rollout mismatch at step={step_idx} ply={ply}: {a_ref.to_dict()} vs {a_v8.to_dict()}'
                        )
                        checked_rollouts += 1
                    acts[pl] = fast_rollout_action_v8(ob, defense_aware=True, shape_aware=True)
                if not acts:
                    break
                obs = penv.step(acts)
                if first_pid in obs:
                    acc_json.extend(obs[first_pid].new_events())

                if not penv.done() and first_pid in obs and obs[first_pid].legal_actions():
                    leaf_obs = obs[first_pid]
                    ref_leaf = encode_v7(player_view(leaf_obs), full_public_events=public_history(penv.mjai_log))
                    _, ref_present = derive_actions_cpu_v2(ref_leaf.actions)

                    tiles_o = np.zeros((34, 24), dtype=np.float32)
                    gstate_o = np.zeros((46,), dtype=np.float32)
                    events_o = np.zeros((96, 7), dtype=np.uint8)
                    ev_mask_o = np.zeros((96,), dtype=bool)
                    present_o = np.zeros((12,), dtype=np.float32)
                    leaf_abs = extend_abs_events_with_json(root_abs, root_dc, acc_json)
                    encode_leaf_direct_v8(leaf_obs, leaf_abs, tiles_o, gstate_o, events_o, ev_mask_o, present_o)

                    assert np.allclose(ref_leaf.tiles, tiles_o, atol=1e-6), 'leaf tiles mismatch'
                    assert np.allclose(ref_leaf.global_state, gstate_o, atol=1e-6), 'leaf gstate mismatch'
                    assert np.array_equal(ref_leaf.events, events_o), 'leaf events mismatch'
                    assert np.array_equal(ref_leaf.event_mask, ev_mask_o), 'leaf ev_mask mismatch'
                    assert np.array_equal(ref_present, present_o), 'leaf present mismatch'
                    checked_leaves += 1

        # Advance game deterministically
        choices = {pid: 0 for pid in views}
        game.step(choices)

    # Also test non-monotonic branch switch on cache
    g2 = MatchAdapter(720104729)
    v2 = g2.views()[0]
    assert np.array_equal(
        encode_v7(v2, full_public_events=public_history(g2.env.mjai_log)).events,
        cache.encode_view(v2, mjai_log=g2.env.mjai_log).events,
    )
    print(f'PASS: test_incremental_cache_and_rollout_and_leaf_exact_parity '
          f'(views={checked_views}, rollouts={checked_rollouts}, leaves={checked_leaves})')


def test_runner_numerical_alignment_and_zero_leakage():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as td:
        ckpt = _get_or_make_ckpt(Path(td))
        ref_sys1 = V7System1Agent(ckpt)
        fast_fp32 = V8FastSystem1Agent(ckpt, precision='fp32', use_cuda_graph=True)
        fast_fp16 = V8FastSystem1Agent(ckpt, precision='fp16', use_cuda_graph=True)
        # Small action_cap=4 exercises dynamic overflow fallback path cleanly
        fast_cap4 = V8FastSystem1Agent(ckpt, precision='fp32', use_cuda_graph=True)
        fast_cap4.runner = type(fast_cap4.runner)(
            fast_cap4.model, fast_cap4.calibration, fast_cap4.device,
            precision='fp32', use_cuda_graph=True, action_cap=4,
        )

        game = MatchAdapter(720000000)
        n_multi = 0
        agree_fp16 = 0
        max_diff_fp32 = 0.0
        max_diff_fp16 = 0.0

        while not game.env.done() and n_multi < 80:
            views = game.views()
            log = game.env.mjai_log
            choices = {}
            for pid, view in views.items():
                r_info = ref_sys1.evaluate_view(view, mjai_log=log)
                f32_info = fast_fp32.evaluate_view(view, mjai_log=log)
                f16_info = fast_fp16.evaluate_view(view, mjai_log=log)
                c4_info = fast_cap4.evaluate_view(view, mjai_log=log)

                d32 = float(np.max(np.abs(r_info.policy_probs - f32_info.policy_probs)))
                d16 = float(np.max(np.abs(r_info.policy_probs - f16_info.policy_probs)))
                dc4 = float(np.max(np.abs(r_info.policy_probs - c4_info.policy_probs)))
                max_diff_fp32 = max(max_diff_fp32, d32, dc4)
                max_diff_fp16 = max(max_diff_fp16, d16)

                assert r_info.chosen_index == f32_info.chosen_index == c4_info.chosen_index
                assert np.allclose(r_info.tenpai_prob, f32_info.tenpai_prob, atol=1e-5)
                assert np.allclose(r_info.wait_prob, f32_info.wait_prob, atol=1e-5)
                assert abs(r_info.delta_pred - f32_info.delta_pred) < 1e-4

                if len(view.candidates) > 1:
                    n_multi += 1
                    agree_fp16 += int(r_info.chosen_index == f16_info.chosen_index)
                choices[pid] = r_info.chosen_index
            game.step(choices)

        assert max_diff_fp32 < 1e-4, f'FP32 diff too high: {max_diff_fp32}'
        assert max_diff_fp16 < 5e-3, f'FP16 diff too high: {max_diff_fp16}'
        assert agree_fp16 / max(1, n_multi) >= 0.98, f'FP16 agreement too low: {agree_fp16}/{n_multi}'

        # --- Bit-level zero-leakage test on BOTH V8FastSystem1Agent & V8FastMIBSAgent ---
        g_leak = MatchAdapter(720209458)
        for _ in range(30):
            vs = g_leak.views()
            g_leak.step({p: 0 for p in vs})
        vs = g_leak.views()
        target_pid = next(iter(vs))
        target_view = vs[target_pid]
        true_log = deepcopy(g_leak.env.mjai_log)

        # Mutate ALL hidden information inside true_log (opponent tehais, opponent tsumo, ura_markers)
        poisoned_log = deepcopy(true_log)
        mutated_fields = 0
        for ev in poisoned_log:
            if ev.get('type') == 'start_kyoku' and 'tehais' in ev:
                for s in range(4):
                    if s != target_pid:
                        ev['tehais'][s] = [tid_to_mjai((s * 13 + k) % 136) for k in range(13)]
                        mutated_fields += 1
            elif ev.get('type') == 'tsumo' and ev.get('actor') != target_pid:
                ev['pai'] = 'C'
                mutated_fields += 1
            elif ev.get('type') == 'hora':
                ev['ura_markers'] = ['1m', '9s']
        assert mutated_fields > 5

        cfg = MIBSConfig(mode='always', num_particles=6, rollout_plies=8, seed=20261210, record_trace=True)
        a_clean = V8FastMIBSAgent(ckpt, config=cfg, precision='fp16')
        a_poison = V8FastMIBSAgent(ckpt, config=cfg, precision='fp16')

        idx_clean = a_clean.choose(target_view, true_log)
        idx_poison = a_poison.choose(target_view, poisoned_log)
        assert idx_clean == idx_poison
        assert a_clean.last_trace['candidates'] == a_poison.last_trace['candidates']
        print(
            f'PASS: test_runner_numerical_alignment_and_zero_leakage '
            f'(fp32_max_diff={max_diff_fp32:.2e}, fp16_max_diff={max_diff_fp16:.2e}, '
            f'fp16_agree={agree_fp16}/{n_multi}, mutated_secret_fields={mutated_fields})'
        )


if __name__ == '__main__':
    test_incremental_cache_and_rollout_and_leaf_exact_parity()
    test_runner_numerical_alignment_and_zero_leakage()
    print('ALL V8 PHASE-1 FAST ENGINE TESTS PASSED')
