import unittest

from evaluate_ablation import aggregate
from evaluate_stop_gradient import contrast,contrasts


class StopGradientEvaluationTests(unittest.TestCase):
    def groups(self):
        groups={}
        for group,rank,wins in [('F0G0',3.,1),('F1G0',2.,2),('F0G1',2.5,1),('F1G1',2.,2)]:
            rows=[dict(seed=s,seat=p,style='toy',rank=rank,rounds=8+p,wins=wins,deal_ins=1,score=25000,
                riichi_rounds=0,post_riichi_deal_in_rounds=0,deal_in_payments=[],win_receipts=[],round_point_changes=[])
                for s in (100,200,300,400,500,600,700,800) for p in range(4)]
            groups[group]=aggregate(rows)
        return groups

    def test_factorial_simple_main_and_interaction_effects(self):
        groups=self.groups();weights=contrasts()
        expected=dict(input_at_G0=-1.,input_at_G1=-.5,gradient_at_F0=-.5,gradient_at_F1=0.,
                      input_main_effect=-.75,gradient_main_effect=-.25,interaction=.5)
        for name,value in expected.items():
            report=contrast(groups,weights[name],'mean_rank')
            self.assertEqual(report['difference'],value)
            self.assertEqual(report['seed_cluster_95_interval'],[value,value])
            self.assertEqual(report['seed_clusters'],8)
            self.assertFalse(report['training_seed_uncertainty_included'])

    def test_rate_denominator_not_mean_of_per_game_rates(self):
        groups=self.groups()
        report=contrast(groups,dict(F1G0=1,F0G0=-1),'win_rate')
        self.assertAlmostEqual(report['difference'],4/38)
        self.assertAlmostEqual(report['seed_cluster_95_interval'][0],4/38)

    def test_unmatched_seat_or_seed_rejected(self):
        groups=self.groups();groups['F1G0']['matches_detail'][0]['seat']=5
        with self.assertRaisesRegex(ValueError,'Unmatched'):
            contrast(groups,dict(F1G0=1,F0G0=-1),'mean_rank')


if __name__=='__main__':unittest.main()
