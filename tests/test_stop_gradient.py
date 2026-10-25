from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from ablation_policy import tensor_hash
from defensive_policy import encode_defensive
from diagnose_event_policy import load_case
from event_policy import inputs,sequence
from stop_gradient_policy import matched_models,StopGradientAgent,save
from train_stop_gradient import policy_objective,risk_objective,clip_and_step


class StopGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.view=load_case(528);x=encode_defensive(cls.view);t,c=sequence(cls.view)
        cls.inp=inputs([(x,t,c)])

    def target(self,positive=True):
        n,a=self.inp[3].shape
        return dict(labels=torch.tensor([0]),kinds=torch.tensor([0]),
            risk=torch.full((n,a,3),float(positive)),risk_mask=torch.ones((n,a,3),dtype=torch.bool))

    def test_common_initialization_freezing_and_actor_feature_factor(self):
        models=matched_models(321)
        self.assertEqual(len(set(tensor_hash(m.state_dict()) for m in models.values())),1)
        with torch.inference_mode():
            outputs={g:m.predict(*self.inp) for g,m in models.items()}
        self.assertTrue(torch.equal(outputs['F0G0']['risk_logits'],outputs['F1G1']['risk_logits']))
        self.assertTrue(torch.equal(outputs['F1G0']['actor_features'],outputs['F1G1']['actor_features']))
        self.assertTrue(torch.equal(outputs['F0G0']['actor_features'],outputs['F0G1']['actor_features']))
        self.assertTrue(torch.equal(outputs['F0G0']['actor_features'][:,:,:195],outputs['F1G0']['actor_features'][:,:,:195]))
        self.assertEqual(float(outputs['F0G0']['actor_features'][:,:,195:].abs().sum()),0.)
        self.assertGreater(float(outputs['F1G0']['actor_features'][:,:,195:198].abs().sum()),0.)
        self.assertEqual(float(outputs['F1G0']['actor_features'][:,:,198:].abs().sum()),0.)
        for m in models.values():
            m.train();self.assertFalse(m.base.training);self.assertFalse(m.provider.training)
            self.assertTrue(all(not p.requires_grad for p in m.provider.parameters()))

    def test_policy_gradient_never_enters_danger_or_provider(self):
        for m in matched_models(322).values():
            with torch.no_grad():m.actor[-1].weight.fill_(.2)
            out=m.predict(*self.inp)
            policy_objective(out,self.target(),self.inp,torch.ones(12)).backward()
            self.assertTrue(all(p.grad is None for p in m.danger.parameters()))
            self.assertTrue(all(p.grad is None for p in m.provider.parameters()))
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.shared_parameters()))

    def test_aux_gradient_only_enters_shared_when_G1(self):
        for g,m in matched_models(323).items():
            out=m.predict(*self.inp);risk_objective(out,self.target()).backward()
            transmitted=any(p.grad is not None and p.grad.abs().sum()>0 for p in m.shared_parameters())
            self.assertEqual(transmitted,g.endswith('G1'))
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.danger.parameters()))
            self.assertTrue(all(p.grad is None for p in m.actor.parameters()))

    def test_G0_policy_update_invariant_to_aux_labels_even_with_gradient_clipping(self):
        # Nonzero actor avoids a vacuous first-layer gradient test.
        original=matched_models(324)['F1G0']
        with torch.no_grad():original.actor[-1].weight.fill_(.2)
        a,b=deepcopy(original),deepcopy(original)
        before=tensor_hash(a.provider.state_dict())
        for m,positive in ((a,True),(b,False)):
            opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001,weight_decay=.01)
            out=m.predict(*self.inp);target=self.target(positive)
            loss=policy_objective(out,target,self.inp,torch.ones(12))+100*risk_objective(out,target)
            loss.backward();clip_and_step(m,opt)
        for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(name,other)
            if not name.startswith('danger.'):self.assertTrue(torch.equal(p,q),name)
        self.assertNotEqual(tensor_hash(a.danger.state_dict()),tensor_hash(b.danger.state_dict()))
        self.assertEqual(before,tensor_hash(a.provider.state_dict()))

    def test_aux_head_perturbation_does_not_change_actor_probability_source(self):
        m=matched_models(325)['F1G1']
        with torch.no_grad():
            m.actor[-1].weight.fill_(.2)
            a=m.predict(*self.inp)
            for p in m.danger.parameters():p.add_(10.)
            b=m.predict(*self.inp)
        self.assertFalse(torch.equal(a['risk_logits'],b['risk_logits']))
        self.assertTrue(torch.equal(a['logits'],b['logits']))
        self.assertTrue(torch.equal(a['actor_features'],b['actor_features']))

    def test_checkpoint_roundtrip_self_contained_and_legal(self):
        m=matched_models(326)['F1G1']
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path=Path(folder)/'model.pth';save(m,path,epoch=0)
            loaded=StopGradientAgent(checkpoint=path)
            with torch.inference_mode():
                a=m.predict(*self.inp);b=loaded.model.predict(*self.inp)
            for k in ('logits','risk_logits','actor_features'):
                self.assertTrue(torch.equal(a[k],b[k]),k)
            self.assertIn(loaded.choose(self.view),range(len(self.view.candidates)))
            self.assertEqual(tensor_hash(m.provider.state_dict()),tensor_hash(loaded.model.provider.state_dict()))


if __name__=='__main__':unittest.main()
