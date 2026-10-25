"""Post-training acceptance; not used to select epochs or train parameters."""
import unittest
import torch

from defensive_policy import encode_defensive,INDEX
from event_policy import EventAgent,sequence,inputs
from diagnose_event_policy import load_case


class EventTrainedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.agent=EventAgent(checkpoint='event_results/best.pth')

    def test_known_weak_hand_regression_still_discards_genbutsu(self):
        v=load_case(528);x=encode_defensive(v);chosen=self.agent.choose(v)
        j=x.indices.index(chosen)
        self.assertTrue(x.actions[j,INDEX['safe_all_riichi']])

    def test_known_six_sou_risk_exceeds_two_man_genbutsu_to_reacher(self):
        v=load_case(528);x=encode_defensive(v);t,c=sequence(v)
        with torch.inference_mode():out=self.agent.model.predict(*inputs([(x,t,c)]))
        unsafe=next(j for j,i in enumerate(x.indices) if v.candidates[i].tile==v.drawn_tile)
        safe=next(j for j,i in enumerate(x.indices) if v.candidates[i].tile//4==1)
        self.assertGreater(float(out['risk_logits'][0,unsafe,2]),float(out['risk_logits'][0,safe,2]))

    def test_trained_heads_changed_and_predictions_are_valid(self):
        initial=EventAgent(checkpoint='event_results/initial.pth').model
        for name in ('danger','loss','rank','history'):
            a=dict(getattr(initial,name).named_parameters());b=dict(getattr(self.agent.model,name).named_parameters())
            self.assertTrue(any(not torch.equal(a[k],b[k]) for k in a))
        v=load_case(433);x=encode_defensive(v);t,c=sequence(v)
        with torch.inference_mode():out=self.agent.model.predict(*inputs([(x,t,c)]))
        self.assertTrue(torch.isfinite(out['risk_logits']).all())
        self.assertTrue((out['loss_scaled']>=0).all())
        self.assertAlmostEqual(float(out['rank_logits'].softmax(-1).sum()),1,places=5)


if __name__=='__main__':unittest.main()
