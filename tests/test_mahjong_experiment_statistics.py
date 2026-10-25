import unittest
import numpy as np

from mahjong_experiment_statistics import analyze,sampled_estimates
from stop_gradient_replication_stats import estimates


def toy(rank,wins=1,rounds=10,score=25000,style='toy'):
    return [dict(seed=s,seat=p,style=style,rank=rank,score=score,rounds=rounds+p,wins=wins,deal_ins=1,
        riichi_rounds=0,post_riichi_deal_in_rounds=0,deal_in_payments=[],win_receipts=[],round_point_changes=[])
        for s in (100,200,300,400) for p in range(4)]


class ManifestBootstrapTests(unittest.TestCase):
    def test_chunked_resamples_bitwise_match_full_array(self):
        rng=np.random.default_rng(42);matrix=rng.integers(1,10,size=(5,128,7)).astype(float)
        td=rng.integers(5,size=(17,5));sd=rng.integers(128,size=(17,128))
        expected=estimates(matrix[td[:,:,None],sd[:,None,:]].sum(2))
        actual=sampled_estimates(matrix,td,sd,chunk_size=4)
        for key in expected:self.assertTrue(np.array_equal(expected[key],actual[key]),key)

    def config(self):
        return dict(training_seeds=[11,12,13,14,15],groups=['F0G0','F1G0','F1G1'],
            evaluation_seeds=[100,200,300,400],styles=['toy'],bootstrap_repeats=300,bootstrap_seed=1,
            primary=[dict(scope='toy',a='F1G1',b='F1G0',metric='mean_rank',confidence=.975)])

    def rows(self):
        r={f'{s}_{g}':toy(rank) for s in (11,12,13,14,15) for g,rank in [('F0G0',3),('F1G0',2.5),('F1G1',2)]}
        r['defensive']=toy(3);return r

    def test_three_cells_five_seeds_and_directional_primary(self):
        d=analyze(self.rows(),self.config())
        self.assertEqual(d['independent_training_seeds'],5)
        self.assertEqual(d['primary'][0]['interval'],[-.5,-.5])
        self.assertEqual(d['primary'][0]['confidence'],.975)
        self.assertEqual(d['primary'][0]['decision'],'favorable_conditional_evidence')
        self.assertEqual(d['pooled_descriptive']['toy']['defensive']['matches'],16)

    def test_conditional_interval_does_not_erase_training_uncertainty(self):
        rows=self.rows()
        for s,rank in zip((11,12,13,14,15),(1,2,3,4,4)):rows[f'{s}_F1G1']=toy(rank)
        d=analyze(rows,self.config())['scopes']['toy']['contrasts']['F1G1-F1G0']['mean_rank']
        self.assertLess(d['ci95'][0],d['ci95'][1])
        lo,hi=d['fixed_training_models_eval_only_ci95'];self.assertAlmostEqual(lo,hi)

    def test_different_rate_denominators(self):
        rows=self.rows()
        for s in (11,12,13,14,15):
            rows[f'{s}_F1G1']=toy(2,wins=2,rounds=20)
        d=analyze(rows,self.config())
        x=d['scopes']['toy']['contrasts']['F1G1-F1G0']['win_rate']
        self.assertAlmostEqual(x['difference'],8/86-4/46)

    def test_unmatched_game_identity_rejected(self):
        rows=self.rows();rows['11_F1G1'][0]['seat']=5
        with self.assertRaisesRegex(ValueError,'Unmatched'):analyze(rows,self.config())

    def test_direct_style_heterogeneity_preserves_pairing(self):
        p=self.config();p['styles']=['cautious','other'];p['primary'][0]['scope']='cautious'
        rows={}
        for s in p['training_seeds']:
            for g in p['groups']:
                rows[f'{s}_{g}']=toy(1 if g=='F1G1' else 2,style='cautious')+toy(2,style='other')
        rows['defensive']=toy(2,style='cautious')+toy(2,style='other')
        d=analyze(rows,p)['style_heterogeneity']['mean_rank']
        self.assertEqual(d['difference'],-1);self.assertEqual(d['ci95'],[-1,-1])


if __name__=='__main__':unittest.main()
