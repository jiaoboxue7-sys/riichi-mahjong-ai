import unittest

import numpy as np

from e6_credit import gae
from evaluate_e6 import outcomes


class TestCredit(unittest.TestCase):
    def test_full_trace_recovers_terminal_advantage(self):
        phi = [.2, .2, -.1, .3, .3]
        values = np.array([.1, .4, -.3, -.2, .2])
        adv, targets = gae(phi, -1/3, values, lam=1.)
        np.testing.assert_allclose(targets, -1/3 - np.array(phi))
        np.testing.assert_allclose(adv, targets-values)

    def test_round_delta_on_last_choice_and_terminal_settlement(self):
        adv, _ = gae([.2,.2,.5,.5], -1., np.zeros(4), lam=0.)
        np.testing.assert_allclose(adv, [0.,.3,0.,-1.5])
        short, _ = gae([.1], 1., [.25])
        np.testing.assert_allclose(short, [.65])

    def test_bad_alignment_rejected(self):
        with self.assertRaises(ValueError):
            gae([0.,.1], 1., [0.])

    def test_first_south_and_multi_ron_count_only_once(self):
        start = dict(type='start_kyoku', bakaze='S', scores=[30000,30000,25000,15000])
        events = [start,dict(type='reach_accepted', actor=1),
                  dict(type='hora',target=0,actor=1), dict(type='hora',target=0,actor=2),
                  dict(type='end_kyoku'),start,dict(type='reach_accepted',actor=0),
                  dict(type='end_kyoku')]
        s = outcomes(events, 0, 2)
        self.assertEqual((s['south_leads'], s['kept_first']), (1,0))
        self.assertEqual((s['opponent_riichi_rounds'],s['deal_ins_after_riichi']), (1,1))
        self.assertEqual(outcomes(events,1,1)['took_first'],1)


if __name__ == '__main__':
    unittest.main()
