import dataclasses
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from env_adapter import Candidate, MatchAdapter, ROOT, player_view
from full_policy import (FullGamePolicy, FullPolicyAgent, KINDS, action_features,
                         collate, encode, local_patterns, save_policy)
from train_full_policy import ppo_update, rollout, round_returns


class FullPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_observation_shapes_and_seat_rotation(self):
        view = next(iter(MatchAdapter(91).views().values()))
        x = encode(view)
        self.assertEqual(x.tiles.shape, (34, 20))
        self.assertEqual(x.global_state.shape, (32,))
        self.assertEqual(x.actions.shape[1], 85)
        self.assertAlmostEqual(float(x.tiles[:, 0].sum()), len(view.hand)/4)
        self.assertEqual(x.global_state[8], 1.)  # Initial actor is dealer.
        self.assertTrue(np.isfinite(x.tiles).all())
        self.assertFalse(any(f.name in ('wall', 'hands', 'ura_indicators')
                             for f in dataclasses.fields(view)))

    def test_all_action_kinds_are_encoded_and_no_helpers_override_model(self):
        for i, kind in enumerate(KINDS):
            self.assertEqual(action_features(Candidate(kind, None, ()), None)[i], 1.)
        view = next(iter(MatchAdapter(91).views().values()))
        # A controlled legal-candidate view tests policy routing, not engine legality.
        view = dataclasses.replace(view, candidates=(Candidate('ron', None, ()),
                                                     Candidate('pass', None, ())))
        model = FullGamePolicy()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            # Force actor to favor PASS despite a RON candidate.
            model.action_features[0].weight[0, 7] = 10
            model.actor[0].weight[0, 96] = 1
            model.actor[2].weight[0, 0] = 1
        self.assertEqual(FullPolicyAgent(model).choose(view), 1)

    def test_response_does_not_expose_another_players_draw(self):
        adapter = MatchAdapter(91)
        obs = next(iter(adapter.observations.values()))
        fields = ('player_id', 'hand', 'hands', 'scores', 'discards', 'melds',
                  'dora_indicators', 'riichi_declared', 'oya', 'round_wind',
                  'honba', 'riichi_sticks', 'kyoku_index')
        fake = SimpleNamespace(**{k: getattr(obs, k) for k in fields})
        fake.legal_actions = obs.legal_actions
        fake.drawn_tile = next(t for t in range(136) if t not in obs.hand)
        self.assertIsNone(player_view(fake).drawn_tile)

    def test_duplicate_copies_merge_but_red_and_drawn_variants_remain(self):
        view = next(iter(MatchAdapter(91).views().values()))
        candidates = tuple(Candidate('discard', tile, ()) for tile in (0, 1, 16, 17))
        view = dataclasses.replace(view, candidates=candidates, drawn_tile=None)
        self.assertEqual(len(encode(view).indices), 3)
        self.assertEqual(len(encode(dataclasses.replace(view, drawn_tile=0)).indices), 4)

    def test_local_patterns_do_not_cross_suit_or_honor_borders(self):
        tiles = torch.zeros(1, 34, 20)
        tiles[0, 8, 0] = .75
        tiles[0, 9, 0] = .5
        tiles[0, 27, 0] = .25
        features = local_patterns(tiles)
        self.assertEqual(features.shape, (1, 34, 9))
        self.assertEqual(float(features[0, 8, 3]), 0.)  # 9m -> no 1p neighbor.
        self.assertEqual(float(features[0, 9, 1]), 0.)
        self.assertEqual(float(features[0, 27, 1]), 0.)
        self.assertEqual(float(features[0, 8, 6]), 1.)  # Three copies.
        self.assertEqual(float(features[0, 8, 7]), 0.)
        view = next(iter(MatchAdapter(92).views().values()))
        model = FullGamePolicy(use_local_patterns=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory)/'model.pth'
            save_policy(model, path)
            loaded = FullPolicyAgent(checkpoint=path)
            self.assertTrue(loaded.model.use_local_patterns)
            inputs = collate([encode(view)])
            self.assertTrue(torch.equal(model(*inputs)[0], loaded.model(*inputs)[0]))

    def test_padding_mask_and_checkpoint(self):
        view = next(iter(MatchAdapter(92).views().values()))
        a = encode(view)
        b = encode(dataclasses.replace(view, candidates=view.candidates[:1]))
        model = FullGamePolicy()
        inputs = collate([a, b])
        logits, values = model(*inputs)
        self.assertTrue(torch.isneginf(logits[1, 1:]).all())
        self.assertEqual(values.shape, (2,))
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory)/'model.pth'
            save_policy(model, path)
            loaded = FullPolicyAgent(checkpoint=path)
            self.assertTrue(torch.equal(model(*inputs)[0], loaded.model(*inputs)[0]))

    def test_round_rewards_do_not_cross_hands_and_credit_double_ron(self):
        records = [('sample', 0, -1., .2)]
        events = [{'type': 'hora', 'actor': 1}, {'type': 'hora', 'actor': 2}, {'type': 'end_kyoku'}]
        self.assertEqual(round_returns(records, events, 1)[0][-1], 1.)
        self.assertEqual(round_returns(records, events, 0)[0][-1], 0.)
        self.assertEqual(round_returns(records, [{'type': 'end_kyoku'}], 1)[0][-1], 0.)

    def test_actual_full_match_ppo_updates_attention(self):
        torch.manual_seed(12)
        model = FullGamePolicy()
        records, result, kinds, opportunities = rollout(model, 519, 0, temperature=.5)
        self.assertTrue(result['completed'])
        self.assertGreater(result['rounds'], 0)
        self.assertGreater(len(records), 0)
        self.assertTrue(all(r[-1] in (0., 1.) for r in records))
        before = model.block.attention.qkv.weight.detach().clone()
        metrics = ppo_update(model, torch.optim.Adam(model.parameters(), lr=.001),
                             records, np.random.default_rng(1), epochs=1, temperature=.5)
        self.assertTrue(all(np.isfinite(list(metrics.values()))))
        self.assertGreater(float((before-model.block.attention.qkv.weight.detach()).norm()), 0.)


if __name__ == '__main__':
    unittest.main()
