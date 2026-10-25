"""Acceptance checks on the actually trained checkpoint, not synthetic weights.

Run AFTER training. Neither these cases nor their outcomes select a checkpoint.
"""
import unittest

import torch

from defensive_policy import DefensiveAgent, encode_defensive, INDEX
from env_adapter import ROOT
from tests.test_defensive_policy import fixture


class TrainedDefensiveRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.agent=DefensiveAgent(checkpoint=ROOT/'defensive_results/best.pth')

    def test_known_four_away_riichi_case_uses_available_genbutsu(self):
        v=fixture(528); x=encode_defensive(v)
        chosen=self.agent.choose(v)
        j=x.indices.index(chosen)
        self.assertEqual(x.actions[j,INDEX['safe_all_riichi']],1,
            'The trained policy still pushes a non-genbutsu from this weak hand')

    def test_known_unthreatened_one_away_case_preserves_wider_progress(self):
        v=fixture(415); x=encode_defensive(v)
        self.assertFalse(any(v.riichi_declared))
        chosen=self.agent.choose(v); j=x.indices.index(chosen)
        self.assertAlmostEqual(x.actions[j,INDEX['shanten']]*6,1)
        self.assertGreaterEqual(round(x.actions[j,INDEX['ukeire']]*136),10,
            'The trained policy still destroys the 67s shape for only six improving copies')


if __name__=='__main__':
    unittest.main()
