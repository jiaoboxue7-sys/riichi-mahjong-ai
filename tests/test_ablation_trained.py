import json
from pathlib import Path
import unittest

import torch

from ablation_policy import AblationAgent, SPECS, tensor_hash
from defensive_policy import DefensiveAgent, encode_defensive, INDEX
from diagnose_event_policy import load_case
from event_policy import inputs, sequence


@unittest.skipUnless(Path('ablation_results/training_report.json').exists(),'Matched training not complete')
class TrainedAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.report=json.loads(Path('ablation_results/training_report.json').read_text(encoding='utf-8'))
        cls.models={n:AblationAgent(checkpoint=Path('ablation_results')/n/'last.pth') for n in SPECS}

    def test_all_final_weights_reload_and_all_base_tensors_identical(self):
        base=tensor_hash(DefensiveAgent(checkpoint='defensive_results/best.pth').model.state_dict())
        for agent in self.models.values():self.assertEqual(tensor_hash(agent.model.base.state_dict()),base)

    def test_exactly_matching_budget_and_batches_and_enabled_heads_updated(self):
        self.assertEqual(self.report['config']['epochs'],12)
        changes=self.report['changes'];digests={r['shared_batch_digest'] for r in changes.values()}
        steps={r['steps'] for r in changes.values()}
        self.assertEqual(len(digests),1);self.assertEqual(len(steps),1)
        # Eight-game windows each retain their short final batch.
        actual=next(iter(steps));minimum=12*((79703+127)//128)
        self.assertGreaterEqual(actual,minimum);self.assertLessEqual(actual,minimum+12*15)
        for name in SPECS:
            history=json.loads((Path('ablation_results')/name/'history.json').read_text(encoding='utf-8'))
            self.assertEqual([r['epoch'] for r in history],list(range(1,13)))
            self.assertEqual(history[-1]['steps'],actual)
        for name,spec in SPECS.items():
            r=changes[name];self.assertTrue(r['base_unchanged']);self.assertEqual(r['qkv_l2'],0.)
            for enabled,module in ((spec['risk'],'danger'),(spec['payment'],'loss'),(spec['rank'],'rank')):
                if enabled:self.assertGreater(r['head_l2'][module],0.)
                else:self.assertEqual(r['head_l2'][module],0.)
            self.assertGreater(r['head_l2']['actor'],0.)

    def test_known_weak_hand_preserves_genbutsu_defense_all_variants(self):
        v=load_case(528);x=encode_defensive(v)
        for name,agent in self.models.items():
            j=x.indices.index(agent.choose(v))
            self.assertTrue(x.actions[j,INDEX['safe_all_riichi']],name)

    def test_predictions_finite_valid_and_disabled_heads_are_absent(self):
        v=load_case(433);x=encode_defensive(v);t,c=sequence(v);inp=inputs([(x,t,c)])
        for name,agent in self.models.items():
            with torch.inference_mode():out=agent.model.predict(*inp)
            self.assertTrue(torch.isfinite(out['logits'][inp[3]]).all())
            for key,enabled in (('risk_logits',SPECS[name]['risk']),('loss_scaled',SPECS[name]['payment']),('rank_logits',SPECS[name]['rank'])):
                if enabled:self.assertTrue(torch.isfinite(out[key]).all())
                else:self.assertIsNone(out[key])
            if out['loss_scaled'] is not None:self.assertTrue((out['loss_scaled']>=0).all())


if __name__=='__main__':unittest.main()
