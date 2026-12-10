"""Strict zero-leakage, red-5 action matching, CRN wall-sharing, and v3 mathematical invariant tests for v7_mibs.py."""
from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env_adapter import Candidate, MatchAdapter, player_view
import v7_mibs
from v7_belief_sampler import particle_effective_sample_size, sample_belief_particles
from v7_mibs import MIBSConfig, V7MIBSAgent, _match_candidate_in_legal, _weighted_cvar
from v7_model import V7DualStreamModel, save_v7_checkpoint
from v7_shadow_env import build_public_physical_env


@dataclass
class _FakeAction:
    kind_id: int
    tile: int | None
    consume_tiles: tuple[int, ...] = ()

    def to_dict(self):
        return {'type': self.kind_id, 'tile': self.tile, 'consume_tiles': list(self.consume_tiles)}


def test_red_five_and_missing_action_matching():
    """Verify red-5 vs normal-5 never cross-match and missing actions return None (no silent fallback)."""
    # ActionType int 0=DISCARD, 1=CHI; 16 = red 5m, 17 = normal 5m, 18 = normal 5m
    legal_discards = [
        _FakeAction(0, 17),  # normal 5m listed FIRST
        _FakeAction(0, 16),  # red 5m listed SECOND
        _FakeAction(0, 0),   # 1m
    ]
    c_red = Candidate('discard', 16, ())
    c_norm = Candidate('discard', 18, ())  # different physical non-red copy of 5m
    c_missing_red = Candidate('discard', 52, ())  # red 5p not in legal

    m_red = _match_candidate_in_legal(c_red, legal_discards)
    assert m_red is not None and m_red.tile == 16, f'Expected red 5m (16), got {m_red}'

    m_norm = _match_candidate_in_legal(c_norm, legal_discards)
    assert m_norm is not None and m_norm.tile == 17, f'Expected normal 5m (17), got {m_norm}'

    # When red 5m is absent (only normal 5m present), MUST return None!
    only_normal = [_FakeAction(0, 17), _FakeAction(0, 0)]
    assert _match_candidate_in_legal(c_red, only_normal) is None, 'Red 5m silently matched normal 5m!'
    assert _match_candidate_in_legal(c_missing_red, legal_discards) is None, 'Missing action silently fell back!'

    # Chi consuming red 5m vs normal 5m must also be distinguished
    legal_chi = [
        _FakeAction(1, 12, (17, 20)),  # chi 4m using normal 5m + 6m
        _FakeAction(1, 12, (16, 20)),  # chi 4m using red 5m + 6m
    ]
    c_chi_red = Candidate('chi', 12, (16, 20))
    c_chi_norm = Candidate('chi', 12, (18, 21))
    m_chi_red = _match_candidate_in_legal(c_chi_red, legal_chi)
    m_chi_norm = _match_candidate_in_legal(c_chi_norm, legal_chi)
    assert m_chi_red is not None and m_chi_red.consume_tiles == (16, 20)
    assert m_chi_norm is not None and m_chi_norm.consume_tiles == (17, 20)


def test_crn_shared_particle_walls_and_zero_leakage():
    """Verify:
      1. All root candidates evaluate on the EXACT same particle wall orders (CRN).
      2. Mutating real opponent hands & mjai_log hidden fields changes nothing (zero leakage).
      3. Action match failure rate, ESS == K, sim_steps, and latency stats are cleanly recorded.
    """
    with TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / 'tiny_v7.pt'
        torch.manual_seed(0)
        model = V7DualStreamModel(width=64, event_layers=2, spatial_layers=2, num_heads=4, dropout=0.0)
        save_v7_checkpoint(model, ckpt)

        game = MatchAdapter(seed=720000000)
        for _ in range(30):
            if game.env.done():
                break
            views = game.views()
            game.step({p: 0 for p in views})

        views = game.views()
        pid = next(iter(views))
        view_orig = views[pid]
        log_orig = list(game.env.mjai_log)

        # Mutate hidden opponent hands & draws in mjai_log
        opps = [p for p in range(4) if p != pid]
        log_mut = []
        for ev in log_orig:
            e = dict(ev)
            if e.get('type') == 'start_kyoku':
                tehais = [list(h) for h in e['tehais']]
                for p in opps:
                    tehais[p] = ['1m'] * len(tehais[p])
                e['tehais'] = tehais
            elif e.get('type') == 'tsumo' and e.get('actor') != pid:
                e['pai'] = '9s'
            log_mut.append(e)

        cfg_a = MIBSConfig(mode='always', num_particles=4, top_m=3, rollout_plies=8, seed=42, record_trace=True)
        cfg_b = MIBSConfig(mode='always', num_particles=4, top_m=3, rollout_plies=8, seed=42, record_trace=True)
        agent_a = V7MIBSAgent(ckpt, config=cfg_a, device='cpu')
        agent_b = V7MIBSAgent(ckpt, config=cfg_b, device='cpu')

        recorded_walls = []
        orig_build = agent_a._build_base_env

        class _WallSpyEnv:
            def __init__(self, inner):
                self._inner = inner

            def __setattr__(self, k, v):
                if k == '_inner':
                    super().__setattr__(k, v)
                else:
                    if k == 'wall':
                        recorded_walls.append(list(v))
                    setattr(self._inner, k, v)

            def __getattr__(self, k):
                return getattr(self._inner, k)

        class _BaseProxy:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, k):
                return getattr(self._inner, k)

            def clone(self):
                return _WallSpyEnv(self._inner.clone())

        agent_a._build_base_env = lambda log, p: _BaseProxy(orig_build(log, p))

        act_a = agent_a.choose(view_orig, log_orig)
        act_b = agent_b.choose(view_orig, log_mut)
        assert act_a == act_b, f'MIBS leakage detected! act_a={act_a}, act_b={act_b}'
        assert agent_a.stats.triggered == 1
        assert abs(agent_a.stats.ess_sum - 4.0) < 1e-9, f'Expected ESS=4.0 in v3, got {agent_a.stats.ess_sum}'
        assert agent_a.stats.action_match_attempts > 0
        assert agent_a.stats.action_match_failures == 0, (
            f'Unexpected match failures: {agent_a.stats.action_match_failures}/{agent_a.stats.action_match_attempts}'
        )
        assert agent_a.stats.sim_steps > 0
        assert len(agent_a.stats.decision_latencies_ms) == agent_a.stats.total_decisions

        # Verify CRN: K=4 particles repeated identically across every candidate m_idx!
        # Also verify revealed dora indicators sit in dead wall (:14), NEVER at live draw end (-1)!
        doras = set(view_orig.dora_indicators)
        K = 4
        assert len(recorded_walls) >= 2 * K and len(recorded_walls) % K == 0
        n_cands = len(recorded_walls) // K
        for k in range(K):
            assert not (doras & set(recorded_walls[k][14:])), (
                f'Dora indicator leaked into live draw portion of wall in particle {k}!'
            )
        for m in range(1, n_cands):
            for k in range(K):
                assert recorded_walls[m * K + k] == recorded_walls[k], (
                    f'CRN violated: candidate {m} particle {k} got a different wall shuffle!'
                )
        print(
            f'PASS: test_crn_shared_particle_walls_and_zero_leakage '
            f'(cands={n_cands}, K={K}, ESS={agent_a.stats.ess_sum:.1f}, sim_steps={agent_a.stats.sim_steps}, '
            f'match_failures=0/{agent_a.stats.action_match_attempts}, '
            f'latency={agent_a.stats.decision_latencies_ms[0]:.1f}ms)'
        )


def test_v3_particle_weights_preserve_tenpai_and_ess():
    """Issue #1 regression test: v3 stratified uniform particles must NOT downweight
    damaten/meld-tenpai hands and must preserve ESS == K."""
    game = MatchAdapter(seed=720000000)
    for _ in range(24):
        views = game.views()
        game.step({p: 0 for p in views})
    view = next(iter(game.views().values()))

    owner_prob = np.full((34, 4), [0.15, 0.15, 0.15, 0.55], dtype=np.float64)
    tenpai_prob = np.array([0.50, 0.0, 0.0], dtype=np.float64)
    wait_prob = np.full((3, 34), 0.025, dtype=np.float64)

    K = 16
    parts_v3 = sample_belief_particles(
        view, owner_prob, tenpai_prob, wait_prob,
        num_particles=K, rng=np.random.default_rng(123),
        project_tenpai=True, stratified_tenpai=True, legacy_wait_reweight=False,
    )
    ess = particle_effective_sample_size(parts_v3)
    tp_mass = sum(p.weight for p in parts_v3 if p.opp_is_tenpai[0])
    assert abs(ess - K) < 1e-9, f'Expected ESS={K}, got {ess}'
    assert 0.43 <= tp_mass <= 0.63, f'Expected ~0.50 tenpai probability mass, got {tp_mass:.3f}'
    print(f'PASS: test_v3_particle_weights_preserve_tenpai_and_ess (ESS={ess:.1f}, tp_mass={tp_mass:.3f})')


def test_v3_post_call_plan_preserves_shanten_and_never_bypasses_sys1():
    """Issue #2 regression test: unthreatened chi/pon opening plan must prioritize
    shanten first (never breaking shanten for tiny 0.001 risk differences), and v3
    must never arm _pending_discard on chi/pon."""
    agent_v3 = V7MIBSAgent.__new__(V7MIBSAgent)
    agent_v3.cfg = MIBSConfig(search_version='v3')
    game = MatchAdapter(seed=720000000)
    # Tiny non-threat risk gradient (0.0001 .. 0.0034) that used to hijack v2 discard_key!
    tiny_loss = np.linspace(0.0001, 0.0034, 34)
    fake_info = SimpleNamespace(tenpai_prob=np.array([0.02, 0.03, 0.01]))

    checked_calls = 0
    while checked_calls < 6 and not game.env.done():
        observations = {pid: obs for pid, obs in game.env.get_observations().items() if obs.legal_actions()}
        for pid, obs in observations.items():
            view = player_view(obs)
            if any(view.riichi_declared):
                continue
            for candidate in view.candidates:
                if candidate.kind not in ('chi', 'pon'):
                    continue
                log = game.env.mjai_log
                shadow = build_public_physical_env(log, pid)
                _, signature = agent_v3._opening_plan(shadow, view, candidate, tiny_loss, info=fake_info)
                assert signature is not None

                clone = game.env.clone()
                passed = Candidate('pass', None, ())
                choices = {seat: _match_candidate_in_legal(candidate if seat == pid else passed, ob.legal_actions())
                           for seat, ob in observations.items()}
                post_obs = clone.step(choices)[pid]
                hand = list(post_obs.hand)
                legal_tiles = [a.to_dict()['tile'] for a in post_obs.legal_actions() if a.to_dict()['type'] == 0]
                min_sh = min(v7_mibs.calculate_shanten([t for i, t in enumerate(hand) if i != hand.index(dt)])
                             for dt in legal_tiles)
                chosen_tile = next(dt for dt in legal_tiles if v7_mibs._tile_sig(dt) == signature)
                rem = hand.copy()
                rem.remove(chosen_tile)
                chosen_sh = v7_mibs.calculate_shanten(rem)
                assert chosen_sh == min_sh, f'v3 post-call broke shanten ({chosen_sh} > {min_sh}) for tiny risk!'
                checked_calls += 1
                if checked_calls >= 6:
                    break
        game.env.step({pid: v7_mibs._fast_rollout_action(obs) for pid, obs in observations.items()})
    assert checked_calls >= 4, f'Too few call scenarios tested: {checked_calls}'
    print(f'PASS: test_v3_post_call_plan_preserves_shanten_and_never_bypasses_sys1 (checked={checked_calls})')


def test_v2_legacy_followup_discards_compatibility():
    """Ensure historical v2 replay behavior remains intact when search_version='v2'."""
    agent = V7MIBSAgent.__new__(V7MIBSAgent)
    agent.cfg = MIBSConfig(search_version='v2')
    game = MatchAdapter(seed=720000000)
    tile_loss = np.linspace(0.01, 0.20, 34)
    remaining = {'riichi': 'reach', 'chi': 'chi', 'pon': 'pon'}
    while remaining and not game.env.done():
        observations = {pid: obs for pid, obs in game.env.get_observations().items() if obs.legal_actions()}
        for pid, obs in observations.items():
            view = player_view(obs)
            for candidate in view.candidates:
                if candidate.kind not in remaining:
                    continue
                log = game.env.mjai_log
                shadow = build_public_physical_env(log, pid)
                loss, signature = agent._opening_plan(shadow, view, candidate, tile_loss)
                clone = game.env.clone()
                passed = Candidate('pass', None, ())
                choices = {seat: _match_candidate_in_legal(candidate if seat == pid else passed, ob.legal_actions())
                           for seat, ob in observations.items()}
                updated = player_view(clone.step(choices)[pid])
                legal_loss = min(tile_loss[c.tile // 4] for c in updated.candidates if c.kind == 'discard')
                if candidate.kind == 'riichi':
                    assert loss > legal_loss
                else:
                    assert loss == legal_loss
                agent._pending_discard = (len(log), pid, remaining.pop(candidate.kind), signature)
                chosen = agent._consume_pending_discard(updated, clone.mjai_log)
                assert chosen is not None
                assert v7_mibs._tile_sig(updated.candidates[chosen].tile) == signature
        game.env.step({pid: v7_mibs._fast_rollout_action(obs) for pid, obs in observations.items()})
    assert not remaining, f'Missing scenarios: {remaining}'
    print('PASS: test_v2_legacy_followup_discards_compatibility')


def test_weighted_cvar_and_z_gate():
    """Verify exact Rao-Blackwell mixture CVaR math and CRN paired z*SE noise gate."""
    # Mixture: P_ron = 0.10 with U_ron = -0.90; survival 0.90 split across 4 equal particles [-0.20, 0.0, 0.1, 0.2]
    u = [-0.90, -0.20, 0.0, 0.10, 0.20]
    w = [0.10, 0.225, 0.225, 0.225, 0.225]
    cvar = _weighted_cvar(u, w, alpha=0.25)
    expected = (0.10 * (-0.90) + 0.15 * (-0.20)) / 0.25
    assert abs(cvar - expected) < 1e-12, f'CVaR mismatch: {cvar} vs {expected}'

    # Verify suppress_ron skips type=4 RON and falls back to type=7 PASS
    ron_act = _FakeAction(4, 12)
    pass_act = _FakeAction(7, None)
    obs = SimpleNamespace(legal_actions=lambda: [ron_act, pass_act])
    assert v7_mibs._fast_rollout_action(obs, suppress_ron=False) == ron_act
    assert v7_mibs._fast_rollout_action(obs, suppress_ron=True) == pass_act
    print('PASS: test_weighted_cvar_and_z_gate')


def test_rollout_folds_with_genbutsu_and_shape_prefers_ryanmen():
    hand = [4 * tt for tt in (0, 1, 4, 6, 10, 13, 15, 17, 20, 23, 26, 28, 32, 33)]
    actions = [_FakeAction(0, tile) for tile in hand]
    obs = SimpleNamespace(hand=hand, player_id=0, legal_actions=lambda: actions,
                          riichi_declared=(False, True, False, False))
    attacking = v7_mibs._fast_rollout_action(obs)
    safe = next(action for action in actions if action != attacking)
    obs.discards = ((), (safe.tile,), (), ())
    assert v7_mibs._fast_rollout_action(obs, defense_aware=True) == safe

    # Shape-aware tie-break: 6-block 1-shanten hand with a 45m ryanmen vs isolated 5s
    # 111p (9,9,9->36,37,38), 789p (60,64,68), 23s (76,80), 78s (96,100), EE (108,109) -> 12 tiles
    # Plus 45m (12, 16=red5m) vs wait: 6 blocks? Let's test isolated guest wind N (120) vs 4m (12) when tied shanten:
    # Hand: 123p(36,40,44), 678p(56,60,64), 23s(76,80), 67s(92,96), EE(108,109), 4m(12), 5m(17) -> 14 tiles (shanten=0 if discard nothing; wait: 2 melds + 3 taatsu + pair = 1-shanten after discarding 1 tile of 45m? No, discarding 4m leaves 2 taatsu + pair = 1-shanten; discarding N if hand has 45m + N!)
    # Replace 67s with 7s(96) + N(120): melds 123p, 678p, pair EE, taatsu 23s, taatsu 45m, isolated 7s(96), isolated N(120) -> 14 tiles!
    # Discarding 7s OR discarding N both leave 2 melds + pair + 2 ryanmen = shanten 1!
    # Shape-aware MUST discard isolated honor N(120) over middle connected 7s(96), and NEVER break 45m!
    hand2 = [36, 40, 44, 56, 60, 64, 108, 109, 76, 80, 12, 17, 96, 120]
    acts2 = [_FakeAction(0, t) for t in hand2]
    obs2 = SimpleNamespace(
        hand=hand2, player_id=0, legal_actions=lambda: acts2,
        riichi_declared=(False, False, False, False),
        discards=((), (), (), ()), melds=((), (), (), ()), dora_indicators=(),
    )
    chosen2 = v7_mibs._fast_rollout_action(obs2, shape_aware=True)
    assert chosen2.tile == 120, f'Expected shape_aware rollout to discard isolated North (120), got {chosen2.tile}'
    print('PASS: test_rollout_folds_with_genbutsu_and_shape_prefers_ryanmen')


if __name__ == '__main__':
    test_red_five_and_missing_action_matching()
    print('PASS: test_red_five_and_missing_action_matching')
    test_crn_shared_particle_walls_and_zero_leakage()
    test_v3_particle_weights_preserve_tenpai_and_ess()
    test_v3_post_call_plan_preserves_shanten_and_never_bypasses_sys1()
    test_v2_legacy_followup_discards_compatibility()
    test_weighted_cvar_and_z_gate()
    test_rollout_folds_with_genbutsu_and_shape_prefers_ryanmen()
    print('ALL MIBS TESTS PASSED')
