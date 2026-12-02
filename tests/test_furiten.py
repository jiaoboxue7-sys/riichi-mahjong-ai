"""Furiten checks against the installed engine, using physical four-player games.

Tenhou reference: https://cdn.tenhou.net/man/ (four-player rules).
All scripted actions are selected from legal_actions(); every step checks tile
and point conservation. Explicitly seeded flags model already-riichi states.
"""
import unittest

from env_adapter import Candidate, MatchAdapter, player_view, validate_state
from riichienv import Conditions, HandEvaluator
from tests.fixture_tools import choose_responses, find_action, rigged_env


YAKU_HAND = '123m555z789p23s11z'  # White dragon; waits 1s / 4s.
CALL_HAND = '222345p67s55666z'  # Green dragon; waits 5s / 8s.


def offered(observations, pid, kind):
    return pid in observations and any(
        Candidate.from_action(a).kind == kind
        for a in observations[pid].legal_actions())


def next_draw(env, tile_type):
    """Reorder only live tiles, retaining the wall length and dead wall."""
    wall = env.wall
    index = next((i for i in range(14, len(wall)) if wall[i] // 4 == tile_type), None)
    if index is None:
        raise ValueError(f'No live fixture tile of type {tile_type}')
    wall[index], wall[-1] = wall[-1], wall[index]
    env.wall = wall


def act(env, observations, pid, kind, tile_type=None):
    choices = choose_responses(observations) if offered(observations, pid, 'pass') else {}
    choices[pid] = find_action(observations[pid], kind, tile_type)
    result = env.step(choices)
    validate_state(env)
    return result


def pass_to_draw(env, observations):
    for _ in range(8):
        if any(offered(observations, pid, 'discard') for pid in observations):
            return observations
        observations = env.step(choose_responses(observations))
        validate_state(env)
    raise AssertionError('Fixture did not reach a draw/discard turn')


def set_riichi(env, pid):
    # A controlled already-accepted declaration, including its conserved deposit.
    for name, value in (('riichi_declared', True), ('riichi_stage', False)):
        flags = getattr(env, name)
        flags[pid] = value
        setattr(env, name, flags)
    scores = env.scores()
    scores[pid] -= 1000
    env.set_state(scores=scores, riichi_sticks=env.riichi_sticks + 1)
    validate_state(env)


def kakan_fixture(own_discard=30):
    """P1 legally pons 4s, then reaches its next turn holding the fourth 4s."""
    env, obs = rigged_env({0: YAKU_HAND, 1: '4441s147m258p123z'}, '4s', oya=2)
    obs = act(env, obs, 2, 'discard', 21)
    obs = act(env, obs, 1, 'pon', 21)  # P0 declines the first ron.
    obs = act(env, obs, 1, 'discard', 0)
    obs = pass_to_draw(env, obs)
    for pid in (2, 3):
        if env.current_player != pid:
            raise AssertionError(f'Expected P{pid} in kakan fixture')
        if pid == 3:
            next_draw(env, own_discard)
        obs = act(env, obs, pid, 'discard', env.drawn_tile // 4)
        obs = pass_to_draw(env, obs)
    obs = act(env, obs, 0, 'discard', own_discard)
    obs = pass_to_draw(env, obs)
    if env.current_player != 1:
        raise AssertionError('Expected P1 kakan turn')
    return env, obs


class DiscardFuritenTests(unittest.TestCase):
    def test_clean_wait_can_ron(self):
        env, obs = rigged_env({1: YAKU_HAND}, '4s')
        obs = act(env, obs, 0, 'discard', 21)
        self.assertTrue(offered(obs, 1, 'ron'))

    def test_own_discard_blocks_both_ends_but_not_tsumo(self):
        for target in (18, 21):
            with self.subTest(target=target):
                env, obs = rigged_env({0: YAKU_HAND, 1: '147m258p369s1234z',
                                      2: '258m369p257s2345z', 3: '369m147p689s3467z'}, '1s')
                next_draw(env, target)
                obs = act(env, obs, 0, 'discard', 18)
                obs = pass_to_draw(env, obs)
                self.assertEqual(env.current_player, 1)
                obs = act(env, obs, 1, 'discard', target)
                self.assertFalse(offered(obs, 0, 'ron'))
                # Finish P2/P3 turns and legally draw the other end ourselves.
                obs = pass_to_draw(env, obs)
                for pid in (2, 3):
                    self.assertEqual(env.current_player, pid)
                    if pid == 3:
                        next_draw(env, 21)
                    obs = act(env, obs, pid, 'discard', env.drawn_tile // 4)
                    obs = pass_to_draw(env, obs)
                self.assertTrue(offered(obs, 0, 'tsumo'))

    def test_called_away_own_discard_still_blocks_other_end(self):
        env, obs = rigged_env({0: YAKU_HAND, 1: '114s147m258p1234z'}, '1s')
        obs = act(env, obs, 0, 'discard', 18)
        called = env.discards[0][-1]
        obs = act(env, obs, 1, 'pon', 18)
        self.assertIn(called, env.discards[0])
        self.assertIn(called, env.melds[1][0].tiles)
        obs = act(env, obs, 1, 'discard', 21)
        self.assertFalse(offered(obs, 0, 'ron'))

    def test_changing_wait_removes_discard_furiten(self):
        # Initially 23s waits 1s/4s; replace 2s with 5s -> 35s waits only 4s.
        env, obs = rigged_env({0: YAKU_HAND}, '1s')
        obs = act(env, obs, 0, 'discard', 18)
        obs = pass_to_draw(env, obs)
        for pid in (1, 2, 3):
            if pid == 3:
                next_draw(env, 22)
            obs = act(env, obs, pid, 'discard', env.drawn_tile // 4)
            obs = pass_to_draw(env, obs)
        next_draw(env, 21)
        obs = act(env, obs, 0, 'discard', 19)
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 1, 'discard', 21)
        self.assertTrue(offered(obs, 0, 'ron'))

    def test_yakuless_end_also_causes_discard_furiten(self):
        # 1m completes two identical 123m sequences; 4m has no ron yaku.
        hand = '12323m456p789s11z'
        env, obs = rigged_env({0: hand}, '4m')
        # Independent scoring confirms the intended one-sided yaku.
        tiles = [t for t in env.hands[0] if t != env.drawn_tile]
        evaluator = HandEvaluator(tiles)
        conditions = Conditions(player_wind=0, round_wind=0)
        self.assertTrue(evaluator.calc(1, conditions=conditions).is_win)
        result = evaluator.calc(env.drawn_tile, conditions=conditions)
        self.assertTrue(result.has_win_shape)
        self.assertFalse(result.is_win)
        next_draw(env, 0)
        obs = act(env, obs, 0, 'discard', 3)
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 1, 'discard', 0)
        self.assertFalse(offered(obs, 0, 'ron'))

    def test_red_and_normal_five_share_furiten_type(self):
        env, obs = rigged_env({0: '123m555z789p46s11z', 1: '5s147m258p369s123z'}, '0s')
        obs = act(env, obs, 0, 'discard', 22)
        self.assertEqual(env.discards[0][-1], 88)
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 1, 'discard', 22)
        self.assertFalse(offered(obs, 0, 'ron'))


class TemporaryFuritenTests(unittest.TestCase):
    def test_real_riichi_declaration_keeps_missed_ron_furiten(self):
        env, obs = rigged_env({0: YAKU_HAND}, '4z')
        next_draw(env, 18)
        obs = act(env, obs, 0, 'riichi')
        obs = act(env, obs, 0, 'discard', 30)
        obs = pass_to_draw(env, obs)
        self.assertTrue(env.riichi_declared[0])
        self.assertFalse(env.riichi_stage[0])
        obs = act(env, obs, 1, 'discard', 18)
        self.assertTrue(offered(obs, 0, 'ron'))
        obs = pass_to_draw(env, obs)
        for pid in (2, 3):
            self.assertEqual(env.current_player, pid)
            if pid == 3:
                next_draw(env, 30)
            obs = act(env, obs, pid, 'discard', env.drawn_tile // 4)
            obs = pass_to_draw(env, obs)
        next_draw(env, 21)
        obs = act(env, obs, 0, 'discard', 30)
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 1, 'discard', 21)
        self.assertFalse(offered(obs, 0, 'ron'))

    def test_discard_furiten_does_not_prevent_riichi_declaration(self):
        env, obs = rigged_env({0: YAKU_HAND}, '1s')
        next_draw(env, 21)
        obs = act(env, obs, 0, 'riichi')
        obs = act(env, obs, 0, 'discard', 18)
        obs = pass_to_draw(env, obs)
        self.assertTrue(env.riichi_declared[0])
        obs = act(env, obs, 1, 'discard', 21)
        self.assertFalse(offered(obs, 0, 'ron'))

    def test_missed_ron_blocks_same_and_other_wait_before_own_turn(self):
        for target in (18, 21):
            with self.subTest(target=target):
                env, obs = rigged_env({0: YAKU_HAND}, '1s', oya=1)
                next_draw(env, target)
                obs = act(env, obs, 1, 'discard', 18)
                self.assertTrue(offered(obs, 0, 'ron'))
                obs = pass_to_draw(env, obs)
                self.assertTrue(env.missed_agari_doujun[0])
                obs = act(env, obs, 2, 'discard', target)
                self.assertFalse(offered(obs, 0, 'ron'))

    def test_yakuless_pass_blocks_yaku_end_in_same_turn(self):
        env, obs = rigged_env({0: '12323m456p789s11z'}, '4m', oya=1)
        next_draw(env, 0)
        obs = act(env, obs, 1, 'discard', 3)
        self.assertFalse(offered(obs, 0, 'ron'))
        self.assertTrue(env.missed_agari_doujun[0])
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 2, 'discard', 0)
        self.assertFalse(offered(obs, 0, 'ron'))

    def test_temporary_furiten_allows_self_draw(self):
        env, obs = rigged_env({0: YAKU_HAND}, '1s', oya=3)
        next_draw(env, 21)
        obs = act(env, obs, 3, 'discard', 18)
        self.assertTrue(offered(obs, 0, 'ron'))
        obs = pass_to_draw(env, obs)
        self.assertTrue(offered(obs, 0, 'tsumo'))

    def test_other_players_reverse_pon_does_not_clear_furiten(self):
        env, obs = rigged_env({0: YAKU_HAND, 1: '77z4s147m258p1234z'}, '1s', oya=1)
        next_draw(env, 33)
        obs = act(env, obs, 1, 'discard', 18)
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 2, 'discard', 33)
        obs = act(env, obs, 1, 'pon', 33)
        obs = act(env, obs, 1, 'discard', 21)
        self.assertTrue(env.missed_agari_doujun[0])
        self.assertFalse(offered(obs, 0, 'ron'))

    def test_own_pon_then_discard_clears_temporary_furiten(self):
        env, obs = rigged_env({0: CALL_HAND}, '5s', oya=1)
        next_draw(env, 31)
        obs = act(env, obs, 1, 'discard', 22)
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 2, 'discard', 31)
        obs = act(env, obs, 0, 'pon', 31)
        self.assertTrue(env.missed_agari_doujun[0])
        next_draw(env, 25)
        obs = act(env, obs, 0, 'discard', 10)
        self.assertFalse(env.missed_agari_doujun[0])
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 1, 'discard', 25)
        self.assertTrue(offered(obs, 0, 'ron'))

    def test_own_draw_discard_clears_but_riichi_pass_persists(self):
        for reached in (False, True):
            with self.subTest(riichi=reached):
                env, obs = rigged_env({0: YAKU_HAND}, '1s', oya=3)
                if reached:
                    set_riichi(env, 0)
                next_draw(env, 30)
                obs = act(env, obs, 3, 'discard', 18)
                self.assertTrue(offered(obs, 0, 'ron'))
                obs = pass_to_draw(env, obs)
                next_draw(env, 21)
                obs = act(env, obs, 0, 'discard', 30)
                self.assertFalse(env.missed_agari_doujun[0])
                obs = pass_to_draw(env, obs)
                obs = act(env, obs, 1, 'discard', 21)
                self.assertEqual(offered(obs, 0, 'ron'), not reached)

    def test_riichi_pass_still_allows_self_draw(self):
        env, obs = rigged_env({0: YAKU_HAND}, '1s', oya=3)
        set_riichi(env, 0)
        next_draw(env, 21)
        obs = act(env, obs, 3, 'discard', 18)
        obs = pass_to_draw(env, obs)
        self.assertTrue(env.riichi_declared[0])
        self.assertTrue(offered(obs, 0, 'tsumo'))

    def test_reset_clears_pass_flags_and_rivers(self):
        env, obs = rigged_env({0: YAKU_HAND}, '1s', oya=3)
        set_riichi(env, 0)
        obs = act(env, obs, 3, 'discard', 18)
        pass_to_draw(env, obs)
        self.assertTrue(env.missed_agari_doujun[0])
        env.reset()
        self.assertFalse(any(env.riichi_declared))
        self.assertFalse(any(env.missed_agari_doujun))
        self.assertFalse(any(env.discards))
        validate_state(env)

    def test_adapter_exposes_only_engine_legal_actions_and_rejects_invalid_index(self):
        env, obs = rigged_env({0: YAKU_HAND}, '1s', oya=1)
        next_draw(env, 21)
        obs = act(env, obs, 1, 'discard', 18)
        obs = pass_to_draw(env, obs)
        obs = act(env, obs, 2, 'discard', 21)
        self.assertFalse(offered(obs, 0, 'ron'))
        for observation in obs.values():
            view = player_view(observation)
            self.assertEqual(view.candidates, tuple(Candidate.from_action(a)
                             for a in observation.legal_actions()))
        adapter = MatchAdapter(91, game_mode='4p-red-single')
        adapter.env, adapter.observations = env, obs
        before = adapter.fingerprint()
        with self.assertRaisesRegex(ValueError, 'Illegal action index'):
            adapter.step({pid: len(o.legal_actions()) for pid, o in obs.items()})
        self.assertEqual(adapter.fingerprint(), before)


class ChankanFuritenTests(unittest.TestCase):
    def test_clean_wait_can_rob_added_kan(self):
        env, obs = kakan_fixture()
        obs = act(env, obs, 1, 'kakan', 21)
        self.assertTrue(offered(obs, 0, 'ron'))
        act(env, obs, 0, 'ron')
        winners = [e for e in env.mjai_log if e['type'] == 'hora']
        self.assertEqual([e['actor'] for e in winners], [0])

    def test_discard_furiten_blocks_rob_on_other_end(self):
        env, obs = kakan_fixture(own_discard=18)
        self.assertTrue(any(t // 4 == 18 for t in env.discards[0]))
        obs = act(env, obs, 1, 'kakan', 21)
        self.assertFalse(offered(obs, 0, 'ron'))

    def test_temporary_furiten_blocks_robbing_added_kan(self):
        env, obs = kakan_fixture()
        # Controlled pre-existing missed-ron flag; tested through the kan path.
        flags = env.missed_agari_doujun
        flags[0] = True
        env.missed_agari_doujun = flags
        obs = act(env, obs, 1, 'kakan', 21)
        self.assertFalse(offered(obs, 0, 'ron'))

    def test_declined_chankan_blocks_rinshan_discard(self):
        for reached in (False, True):
            with self.subTest(riichi=reached):
                env, obs = kakan_fixture()
                if reached:
                    set_riichi(env, 0)
                obs = act(env, obs, 1, 'kakan', 21)
                self.assertTrue(offered(obs, 0, 'ron'))
                obs = pass_to_draw(env, obs)
                self.assertTrue(env.missed_agari_doujun[0])
                obs = act(env, obs, 1, 'discard', 18)
                self.assertFalse(offered(obs, 0, 'ron'))


if __name__ == '__main__':
    unittest.main()
