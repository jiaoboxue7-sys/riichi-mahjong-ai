import unittest

from evaluate_ablation import aggregate, paired, trace_statistics
from summarize_rank_replication import crossed_interval


class AblationEvaluationTests(unittest.TestCase):
    def test_round_changes_include_riichi_deposit_and_terminal_pot(self):
        record=dict(seed=71000,result=dict(rounds=2,wins=[1,0,0,0],deal_in_rounds=[1,0,0,0],
                    ranks=[2,1,3,4],scores=[26000,30000,24000,20000]),mjai_events=[
            dict(type='start_kyoku',scores=[25000]*4),dict(type='reach_accepted',actor=0),
            dict(type='hora',actor=1,target=0,deltas=[-3900,4900,0,0]),dict(type='end_kyoku'),
            dict(type='start_kyoku',scores=[20100,29900,25000,25000]),
            dict(type='hora',actor=0,target=2,deltas=[5900,0,-5900,0]),dict(type='end_kyoku')])
        r=trace_statistics(record,0)
        self.assertEqual(r['round_point_changes'],[-4900,5900])
        self.assertEqual(r['post_riichi_deal_in_rounds'],1)
        self.assertEqual(r['riichi_rounds'],1)

    def test_double_ron_counts_one_post_riichi_round_but_two_payments(self):
        record=dict(seed=71000,result=dict(rounds=1,wins=[0,1,1,0],deal_in_rounds=[1,0,0,0],
                    ranks=[4,1,2,3],scores=[16100,29900,29000,25000]),mjai_events=[
            dict(type='start_kyoku',scores=[25000]*4),dict(type='reach_accepted',actor=0),
            dict(type='hora',actor=1,target=0,deltas=[-3900,4900,0,0]),
            dict(type='hora',actor=2,target=0,deltas=[-4000,0,4000,0]),dict(type='end_kyoku')])
        r=trace_statistics(record,0)
        self.assertEqual(r['deal_ins'],1);self.assertEqual(r['post_riichi_deal_in_rounds'],1)
        self.assertEqual(r['deal_in_payments'],[3900,4000])

    def test_paired_bootstrap_is_seed_clustered_and_preserves_rate_denominators(self):
        def rows(shift):
            return [dict(seed=s,seat=p,rounds=p+8,wins=2+shift,deal_ins=1,rank=3-shift,score=25000+shift*1000,
                riichi_rounds=1,post_riichi_deal_in_rounds=0,deal_in_payments=[],win_receipts=[],round_point_changes=[])
                for s in range(71000,71008) for p in range(4)]
        a,b=aggregate(rows(1)),aggregate(rows(0))
        r=paired(a,b,'mean_rank')
        self.assertEqual(r['independent_seed_clusters'],8)
        self.assertEqual(r['seed_cluster_95_interval'],[-1.,-1.])
        w=paired(a,b,'win_rate');expected=4/(8+9+10+11)
        self.assertAlmostEqual(w['difference'],expected)
        self.assertAlmostEqual(w['seed_cluster_95_interval'][0],expected)

    def test_replication_interval_retains_training_seed_variation(self):
        reports=[]
        for shift in (-1,0,1):
            groups={}
            for name,rank in (('B',2),('R',2+shift)):
                rows=[dict(seed=s,seat=p,rank=rank) for s in range(71000,71008) for p in range(4)]
                groups[name]=dict(styles=dict(frozen_neural=dict(mean_rank=rank,matches_detail=rows)))
            reports.append(dict(groups=groups))
        result=crossed_interval(reports,'mean_rank')
        self.assertEqual(result['difference'],0.)
        lo,hi=result['training_and_evaluation_seed_crossed_bootstrap_95_interval']
        self.assertLess(lo,0.);self.assertGreater(hi,0.)


if __name__=='__main__':unittest.main()
