"""Local-table integration: visibility, legal user input and complete games."""
import unittest

from local_game import LocalGame, round_summary, tile_name


class LocalTableTests(unittest.TestCase):
    def test_bird_tile_names(self):
        self.assertEqual([tile_name(t) for t in range(72, 76)], ['幺鸡'] * 4)
        self.assertEqual(tile_name(76), '2索')
        self.assertEqual(tile_name(88), '赤5索')

    def test_checkpoint_selection_and_rejection(self):
        game = LocalGame()
        initial = game.start(checkpoint='defensive_results/initial.pth')
        self.assertEqual(initial['model']['id'], 'defensive_results/initial.pth')
        first_agent = game.agent
        state = game.start(checkpoint='defensive_results/best.pth')
        self.assertEqual(state['model']['progress'], '第 16 轮 / 共 16 轮')
        self.assertIsNot(first_agent, game.agent)
        revision = state['revision']
        with self.assertRaises(ValueError):
            game.start(checkpoint='../outside.pth')
        self.assertEqual(game.state()['revision'], revision)
        baseline = game.start(policy='baseline')
        self.assertIsNone(baseline['model'])

    def test_human_visibility_and_stale_action(self):
        game = LocalGame()
        state = game.start(policy='baseline')
        self.assertTrue(state['waiting'])
        self.assertTrue(all(t is not None for t in state['players'][0]['hand']))
        for p in state['players'][1:]:
            self.assertTrue(all(t is None for t in p['hand']))
        old = state['revision']
        game.advance(old, state['actions'][0]['index'])
        with self.assertRaises(ValueError):
            game.advance(old, 0)

    def test_invalid_action_does_not_mutate(self):
        game = LocalGame()
        state = game.start(policy='baseline')
        before = game.adapter.fingerprint()
        with self.assertRaises(ValueError):
            game.advance(state['revision'], 999)
        self.assertEqual(before, game.adapter.fingerprint())
        self.assertEqual(state['revision'], game.state()['revision'])

    def test_four_ai_finish_half_game(self):
        game = LocalGame()
        state = game.start(mode='watch', policy='baseline')
        for _ in range(20000):
            if state['settlement']:
                state = game.acknowledge(state['revision'])
                continue
            if state['done']:
                break
            state = game.advance(state['revision'])
        self.assertTrue(state['done'])
        self.assertEqual(sorted(state['ranks']), [1, 2, 3, 4])
        self.assertEqual(sum(p['score'] for p in state['players']), 100000)

    def test_human_completes_game_at_each_seat(self):
        for seat in range(4):
            game = LocalGame()
            state = game.start(policy='baseline', seat=seat, seed=44)
            for _ in range(20000):
                if state['settlement']:
                    state = game.acknowledge(state['revision'])
                    continue
                if state['done']:
                    break
                # Drive the human seat through the same public decision API.
                action = game.agent.choose(game.adapter.views()[seat]) if state['waiting'] else None
                state = game.advance(state['revision'], action)
                for p in state['players']:
                    if p['id'] != seat:
                        self.assertTrue(all(t is None for t in p['hand']))
            self.assertTrue(state['done'], f'seat {seat}')

    def test_settlement_freezes_next_hand_and_requires_ack(self):
        game = LocalGame()
        state = game.start(mode='watch', policy='baseline', seed=42)
        for _ in range(1000):
            previous = state
            state = game.advance(state['revision'])
            if state['settlement']:
                break
        self.assertIsNotNone(state['settlement'])
        h = state['settlement']
        self.assertEqual(len(state['history']), 1)
        self.assertEqual(state['round'], previous['round'])
        self.assertEqual([p['hand'] for p in state['players']], [p['hand'] for p in previous['players']])
        self.assertEqual(h['after'], list(game.adapter.env.scores()))
        self.assertEqual(sum(h['net']), h['pot_paid']-sum(h['deposits']))
        for i in range(4):
            self.assertEqual(h['before'][i]+h['delta'][i], h['after'][i])
        fingerprint = game.adapter.fingerprint()
        with self.assertRaises(ValueError):
            game.advance(state['revision'])
        self.assertEqual(fingerprint, game.adapter.fingerprint())
        next_state = game.acknowledge(state['revision'])
        self.assertIsNone(next_state['settlement'])
        self.assertEqual(len(next_state['history']), 1)
        with self.assertRaises(ValueError):
            game.acknowledge(state['revision'])

    def test_double_ron_deposits_and_draw_accounting(self):
        start = dict(type='start_kyoku', bakaze='E', kyoku=1, honba=0,
                     kyotaku=1, scores=[25000]*4)
        events = [start, dict(type='reach_accepted', actor=0),
                  dict(type='hora', actor=1, target=3, deltas=[0, 10000, 0, -8000]),
                  dict(type='hora', actor=2, target=3, deltas=[0, 0, 3900, -3900])]
        h = round_summary(events, [24000, 35000, 28900, 13100], 1)
        self.assertEqual(len(h['wins']), 2)
        self.assertEqual(h['delta'], [0, 10000, 3900, -11900])
        self.assertEqual(h['net'], [-1000, 10000, 3900, -11900])
        self.assertEqual(h['pot_paid'], 2000)
        self.assertEqual(h['final_award'], [0]*4)
        draw = round_summary([start, dict(type='ryukyoku', reason='exhaustive_draw',
                                         deltas=[3000, -1000, -1000, -1000])],
                             [28000, 24000, 24000, 24000], 2)
        self.assertFalse(draw['wins'])
        self.assertEqual(draw['pot_paid'], 0)
        self.assertEqual(draw['pot_before'], 1000)
        # A final drawn hand awards the leftover pot to the final leader.
        final_draw = round_summary([start, dict(type='ryukyoku', reason='exhaustive_draw',
                                               deltas=[3000, -1000, -1000, -1000])],
                                   [29000, 24000, 24000, 24000], 3)
        self.assertEqual(final_draw['final_award'], [1000, 0, 0, 0])
        self.assertEqual(final_draw['pot_paid'], 1000)


if __name__ == '__main__':
    unittest.main()
