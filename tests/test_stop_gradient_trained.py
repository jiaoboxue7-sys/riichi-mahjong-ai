import json
from pathlib import Path
import unittest

import torch

from ablation_policy import tensor_hash
from defensive_policy import encode_defensive
from diagnose_event_policy import load_case
from event_policy import inputs,sequence
from stop_gradient_policy import StopGradientAgent,SPECS

ROOT=Path('stop_gradient_results')


@unittest.skipUnless((ROOT/'training_report.json').exists(),'Matched training is not consolidated yet')
class TrainedStopGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.report=json.loads((ROOT/'training_report.json').read_text(encoding='utf-8'))
        cls.models={g:StopGradientAgent(checkpoint=ROOT/g/'last.pth').model for g in SPECS}

    def test_common_budget_batches_initialization_and_frozen_modules(self):
        config=self.report['config']
        self.assertEqual(len(set(config['initial_full_hashes'].values())),1)
        digests=set();steps=set()
        for g,m in self.models.items():
            saved=torch.load(ROOT/g/'last.pth',weights_only=True)
            self.assertEqual(saved['epoch'],config['epochs']);self.assertTrue(saved['trained'])
            self.assertEqual(saved['seed'],config['seed']);self.assertEqual(saved['factors'],SPECS[g])
            self.assertEqual(tensor_hash(m.base.state_dict()),config['base_parameter_hash'])
            self.assertEqual(tensor_hash(m.provider.state_dict()),config['provider_parameter_hash'])
            history=json.loads((ROOT/g/'history.json').read_text(encoding='utf-8'))
            self.assertEqual(len(history),config['epochs'])
            digests.add(tuple(r['shared_batch_digest'] for r in history));steps.add(tuple(r['steps'] for r in history))
        self.assertEqual(len(digests),1);self.assertEqual(len(steps),1)

    def test_all_heads_and_residuals_really_trained(self):
        for g,change in self.report['changes'].items():
            for module in ('history','board','state','danger','actor'):
                self.assertGreater(change['module_l2'][module],0.,g+'/'+module)
            self.assertTrue(change['base_unchanged']);self.assertTrue(change['provider_unchanged'])

    def test_provider_features_equal_despite_different_trained_shared_encoders(self):
        view=load_case(433);x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
        with torch.inference_mode():outputs={g:m.predict(*inp) for g,m in self.models.items()}
        self.assertTrue(torch.equal(outputs['F1G0']['actor_features'][:,:,195:198],outputs['F1G1']['actor_features'][:,:,195:198]))
        for g,out in outputs.items():
            self.assertTrue(torch.isfinite(out['logits'][inp[3]]).all())
            self.assertTrue(torch.isfinite(out['risk_logits']).all())
            if g.startswith('F0'):self.assertEqual(float(out['actor_features'][:,:,195:].abs().sum()),0.)


if __name__=='__main__':unittest.main()
