import json
import unittest

from replicate_stop_gradient import ROOT, EVAL_SEEDS, TRAIN_SEEDS
from stop_gradient_replication_stats import crossed_summary


def toy(rank, wins=1, rounds=10, score=25000):
    return [dict(seed=s,seat=p,style='toy',rank=rank,score=score,rounds=rounds+p,wins=wins,deal_ins=1)
            for s in (100,200,300,400) for p in range(4)]


class CrossedBootstrapTests(unittest.TestCase):
    def test_constant_paired_effect_and_baseline_not_counted_three_times(self):
        d=crossed_summary(dict(F0G0=[toy(3)]*3,F1G0=[toy(2)]*3),toy(4),(100,200,300,400),500)
        self.assertEqual(d['contrasts']['F1G0-F0G0']['mean_rank']['ci95'],[-1.,-1.])
        self.assertEqual(d['baseline_unique_games'],16)
        self.assertEqual(d['baseline_training_replicates'],0)
        self.assertTrue(d['training_seed_uncertainty_included'])

    def test_training_uncertainty_present_when_evaluation_seeds_all_identical(self):
        d=crossed_summary(dict(F0G0=[toy(2)]*3,F1G0=[toy(1),toy(2),toy(3)]),toy(2),(100,200,300,400),1000)
        interval=d['contrasts']['F1G0-F0G0']['mean_rank']['ci95']
        self.assertLess(interval[0],0);self.assertGreater(interval[1],0)
        self.assertEqual(d['groups']['defensive']['mean_rank']['ci95'],[2.,2.])

    def test_rates_keep_model_specific_denominators_and_macro_train_average(self):
        reps=dict(F0G0=[toy(2,wins=1,rounds=8)]*3,
                  F1G0=[toy(2,wins=2,rounds=8),toy(2,wins=1,rounds=16),toy(2,wins=3,rounds=12)])
        d=crossed_summary(reps,toy(2),(100,200,300,400),500)
        expected=(8/38+4/70+12/54)/3-4/38
        self.assertAlmostEqual(d['contrasts']['F1G0-F0G0']['win_rate']['difference'],expected)

    def test_duplicate_and_unmatched_identities_rejected(self):
        a=toy(2);bad=toy(2);bad[0]['seat']=99
        with self.assertRaisesRegex(ValueError,'Unmatched'):
            crossed_summary(dict(F0G0=[a],F1G0=[bad]),a,(100,200,300,400),20)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            crossed_summary(dict(F0G0=[a+a],F1G0=[a+a]),a,(100,200,300,400),20)

    def test_preregistered_new_spacing_and_training_replicates(self):
        self.assertEqual(len(TRAIN_SEEDS),3);self.assertEqual(len(set(TRAIN_SEEDS)),3)
        self.assertEqual(len(EVAL_SEEDS),32)
        self.assertTrue(all(b-a==104729 for a,b in zip(EVAL_SEEDS,EVAL_SEEDS[1:])))
        p=json.loads((ROOT/'preregistration.json').read_text(encoding='utf-8'))
        self.assertEqual(p['unused_seed_audit']['overlap'],[])
        self.assertEqual(p['expected_games']['unique_total'],3584)


@unittest.skipUnless((ROOT/'training_report.json').exists(),'Three paired trainings not yet complete')
class MatchedTrainingReplicationTests(unittest.TestCase):
    def test_three_pairs_completed_and_frozen(self):
        d=json.loads((ROOT/'training_report.json').read_text(encoding='utf-8'))
        self.assertTrue(d['completed']);self.assertEqual(len(d['reports']),3)
        self.assertTrue(d['all_pairs_initialization_and_batches_matched'])
        hashes=[]
        for seed,r in d['reports'].items():
            self.assertEqual(r['config']['epochs'],12)
            self.assertEqual(len(set(r['config']['initial_full_hashes'].values())),1)
            hashes.append(next(iter(r['config']['initial_full_hashes'].values())))
            self.assertEqual(len({v['batch_digest'] for v in r['changes'].values()}),1)
            for v in r['changes'].values():
                self.assertTrue(v['base_unchanged']);self.assertTrue(v['provider_unchanged'])
                for module in ('actor','history','state','danger'):self.assertGreater(v['module_l2'][module],0)
        self.assertEqual(len(set(hashes)),3)

    def test_final_checkpoint_metadata_and_default_file_integrity(self):
        import torch
        from danger_calibration import sha
        from stop_gradient_policy import FORMAT
        p=json.loads((ROOT/'preregistration.json').read_text(encoding='utf-8'))
        self.assertEqual(sha('defensive_results/best.pth'),p['base_sha256'])
        for seed in TRAIN_SEEDS:
            for group in ('F0G0','F1G0'):
                c=torch.load(ROOT/'runs'/str(seed)/group/'last.pth',weights_only=True,map_location='cpu')
                self.assertEqual(c['format'],FORMAT);self.assertEqual(c['seed'],seed)
                self.assertEqual(c['epoch'],12);self.assertTrue(c['trained'])
                self.assertEqual(c['group'],group);self.assertFalse(c['factors']['shared_aux_gradient'])


@unittest.skipUnless((ROOT/'match_audit.json').exists(),'Full replay audit not yet complete')
class MatchReplicationAuditTests(unittest.TestCase):
    def test_all_3584_games_balanced_and_exact_replayed(self):
        d=json.loads((ROOT/'match_audit.json').read_text(encoding='utf-8'))
        self.assertTrue(d['completed']);self.assertEqual(d['exact_replays_verified'],3584)
        self.assertEqual(d['layout_audit']['cross_seed_reused_start_layouts'],0)
        keys=set(e['key'] for e in d['trace_audit']);self.assertEqual(len(keys),7)
        expected={(s,p,style) for s in EVAL_SEEDS for p in range(4) for style in ('speed','cautious','calling','frozen_neural')}
        for key in keys:
            rows=[e for e in d['trace_audit'] if e['key']==key]
            self.assertEqual(len(rows),512)
            self.assertEqual({(e['seed'],e['seat'],e['style']) for e in rows},expected)


if __name__=='__main__':unittest.main()
