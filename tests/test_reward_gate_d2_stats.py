import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from reward_gate_d2_stats import gate_stats, optimizer_stats
from v6_public_context import encode_public


def decision(wind, scores):
    # Encode a public observation for seat 2 without starting a game.
    view = SimpleNamespace(player_id=2, scores=scores, round_wind=wind, kyoku_number=1,
                           discards=[[]]*4, melds=[[]]*4, meld_opened=[[]]*4,
                           hand=list(range(13)), counts=[4, 4, 4, 1]+[0]*30,
                           dora_indicators=[], drawn_tile=None, oya=0,
                           candidates=[SimpleNamespace(kind='pass', tile=None, consume_tiles=[])],
                           riichi_declared=[False]*4, honba=0, riichi_sticks=0)
    return encode_public(view), 0, 0.


class GateStatsTests(unittest.TestCase):
    def test_relative_scores_winds_and_ties(self):
        east = decision(0, [21000, 22000, 34000, 23000])
        south = decision(1, [34000, 22000, 21000, 23000])
        west = decision(2, [25000]*4)
        data = [([east, south], 1., [0., 1.]), ([west], -1., [-1.])]
        out = gate_stats(data, [.2, .8, .5])
        json.dumps(out, allow_nan=False)
        self.assertEqual(out['alpha_east'], out['alpha_leading'])
        self.assertEqual(out['alpha_south'], out['alpha_chasing'])
        self.assertEqual(out['alpha_leading'], .2)
        self.assertEqual(out['alpha_chasing'], .8)
        self.assertEqual(out['alpha_tied'], .5)
        self.assertEqual(out['alpha_tied_count'], 1)
        self.assertEqual(out['alpha_count'], 3)
        self.assertAlmostEqual(out['alpha_std'], np.sqrt(.06))
        self.assertAlmostEqual(out['alpha_p95'] - out['alpha_p05'], .54)

    def test_one_decision_and_empty_groups(self):
        out = gate_stats([([decision(0, [25000]*4)], 1., [1.])], [.5])
        self.assertIsNone(out['alpha_south'])
        self.assertIsNone(out['alpha_leading'])
        self.assertEqual(out['alpha_chasing_count'], 0)
        self.assertEqual(out['alpha_std'], 0.)

    def test_invalid_input(self):
        sample = decision(1, [25000]*4)
        data = [([sample], 1., [1.])]
        for weights in ([], [.2, .3], [np.nan], [1.1]):
            with self.assertRaises(ValueError):
                gate_stats(data, weights)
        sample[0].global_state[12] = 1
        with self.assertRaisesRegex(ValueError, 'wind'):
            gate_stats(data, [.5])
        with self.assertRaises(ValueError):
            gate_stats([], [])

    def test_analytic_adam_moments_and_missing_state(self):
        layer = torch.nn.Linear(2, 1, bias=False)
        opt = torch.optim.Adam(layer.parameters(), eps=.5, betas=(.9, .5))
        with self.assertRaisesRegex(ValueError, 'Missing'):
            optimizer_stats(layer, opt)
        self.assertFalse(opt.state)
        # Synthetic state, no actual optimizer step. Corrected RMS = [0.25, 0.75].
        opt.state[layer.weight] = dict(step=torch.tensor(2.),
                                       exp_avg_sq=.75 * torch.tensor([[.25, .75]]).square())
        out = optimizer_stats(layer, opt)['weight']
        json.dumps(out, allow_nan=False)
        self.assertEqual(out['rms_median'], .5)
        self.assertEqual(out['rms_max'], .75)
        self.assertEqual(out['below_eps_fraction'], .5)


if __name__ == '__main__':
    unittest.main()
