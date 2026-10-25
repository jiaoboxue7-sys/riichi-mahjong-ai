import unittest
from types import SimpleNamespace

from env_adapter import Candidate, MatchAdapter
from local_game import LocalGame, round_summary
from match_agents import BaselineAgent
from tests.fixture_tools import ron_fixture, find_action, rigged_env
from win_details import capture_win, attach_win_details, marker_id, next_dora


class WinDetailTests(unittest.TestCase):
    def test_indicator_cycles_and_honor_markers(self):
        self.assertEqual([next_dora(q) for q in [8, 17, 26, 30, 33]], [0, 9, 18, 27, 31])
        self.assertEqual([marker_id(x)//4 for x in ['E', 'F', 'C', '5mr']], [27, 32, 33, 4])

    def test_exact_double_ron_with_honba_and_pot(self):
        e, obs = ron_fixture(players=2, mode='4p-red-half', honba=2, kyotaku=2)
        obs = e.step({0: find_action(obs[0], 'discard', 27)})
        actions = {p: find_action(o, 'ron' if p in (1, 2) else 'pass') for p, o in obs.items()}
        captured = {p: capture_win(e, p, Candidate.from_action(actions[p])) for p in (1, 2)}
        e.step(actions)
        events = e.mjai_log
        end = next(i for i, x in enumerate(events) if x['type'] == 'end_kyoku')
        start = next(i for i, x in enumerate(events) if x['type'] == 'start_kyoku')
        summary = round_summary(events[start:end+1], list(e.scores()), 1)
        attach_win_details(summary, captured)
        self.assertEqual(len(summary['wins']), 2)
        self.assertEqual([w['details']['honba'] for w in summary['wins']], [2, 0])
        self.assertTrue(all(w['details']['verified'] for w in summary['wins']))
        for w in summary['wins']:
            d = w['details']
            self.assertEqual(len(d['concealed'])+1+sum(len(m['tiles']) for m in d['melds']), 14)
            self.assertEqual(d['ura_indicators'], [])

    def test_tsumo_complete_hand_not_duplicated(self):
        e, obs = rigged_env({0:'123m123p123s1112z'}, draw='2z')
        d = capture_win(e, 0, Candidate.from_action(find_action(obs[0], 'tsumo')))
        self.assertEqual(len(d['concealed']), 13)
        self.assertNotIn(d['winning_tile'], d['concealed'])
        self.assertEqual(d['base_total'], d['tsumo_child']*3)
        self.assertTrue(d['dealer'])

    def test_dora_red_and_ura_counted_separately(self):
        e, obs = rigged_env({0:'123m123p123s406p2z'}, draw='2z')
        # Explicit calculator fixture: 4p points at the red 5p, E at two S.
        proxy = SimpleNamespace(**{k:getattr(e,k) for k in
            ['hands', 'melds', 'wall', 'is_rinshan_flag', 'is_first_turn', 'oya', 'round_wind', 'drawn_tile']})
        proxy.riichi_declared = [True, False, False, False]
        proxy.dora_indicators = [marker_id('4p')]
        proxy.mjai_log = [e.mjai_log[1], dict(type='reach_accepted', actor=0)]
        proxy._get_ura_markers = lambda: ['E']
        d = capture_win(proxy, 0, Candidate.from_action(find_action(obs[0], 'tsumo')))
        self.assertEqual(d['bonuses'], dict(dora=1, red=1, ura=2))
        self.assertEqual(sum(y['han'] for y in d['yaku']), d['han'])

    def test_yakuman_respects_project_single_multiplier_flags(self):
        e, obs = rigged_env({0:'19m19p19s1234567z'}, draw='1z')
        d = capture_win(e, 0, Candidate.from_action(find_action(obs[0], 'tsumo')))
        self.assertTrue(d['yakuman'])
        # Thirteen-sided kokushi is one yakuman under this project's flags;
        # the initial dealer draw separately supplies tenhou.
        self.assertEqual(d['han'], 26)
        self.assertEqual(d['base_total'], 96000)

    def test_real_riichi_ippatsu_chiitoitsu_matches_engine(self):
        g = LocalGame()
        s = g.start(mode='watch', policy='baseline', seed=42)
        for _ in range(2000):
            s = g.advance(s['revision'])
            if s['settlement']:
                break
        w = s['settlement']['wins'][0]
        d = w['details']
        self.assertEqual((d['han'], d['fu']), (7, 25))
        self.assertEqual({y['id'] for y in d['yaku']}, {2, 25, 27, 30})
        self.assertTrue(d['riichi'])
        self.assertTrue(d['ura_indicators'])
        self.assertEqual(d['base_total'], 12000)
        self.assertTrue(d['verified'])

    def test_only_completed_winner_reveals_tiles_in_human_mode(self):
        g = LocalGame()
        s = g.start(mode='human', policy='baseline', seed=42, seat=0)
        for _ in range(2000):
            a = g.agent.choose(g.adapter.views()[0]) if s['waiting'] else None
            s = g.advance(s['revision'], a)
            if s['settlement']:
                break
            self.assertEqual(s['history'], [])
            for p in s['players'][1:]:
                self.assertTrue(all(t is None for t in p['hand']))
        self.assertEqual(s['settlement']['wins'][0]['actor'], 1)
        self.assertEqual(len(s['settlement']['wins'][0]['details']['concealed']), 13)
        for p in s['players'][1:]:
            self.assertTrue(all(t is None for t in p['hand']))


if __name__ == '__main__':
    unittest.main()
