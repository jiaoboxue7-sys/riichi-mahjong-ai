"""Frozen CPU fixtures. Never call optimizer.step, rollout or live opponents."""
import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
import train_e
from e_gate_features import phase_prior, hand_features
from e_policy import EPolicy, heads, fuse, scale_from_rows, variances
from e_preflight import gradient_check, probes, synthetic_checks
from v6_public_policy import PublicContextPolicy


class EGateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        torch.set_num_threads(1)
        self.m = EPolicy(PublicContextPolicy(16,1,2),heads(16),'E5',(.03,.05,.08))
        self.state = torch.zeros(4,46)
        self.state[:,12] = self.state[:,32] = self.state[:,37] = 1

    def test_phase_and_information(self):
        synthetic_checks(self.m, 16)
        self.state[0,13] = 1
        with self.assertRaises(ValueError):
            phase_prior(self.state)
        tiles = torch.zeros(4,34,21)
        tiles[:, :13,0] = tiles[:, :13,20] = .25
        tiles[0,0,5] = .25
        tiles[0,0,20] = .5
        self.state[0,5] = 1
        x = hand_features(tiles,self.state)
        self.assertAlmostEqual(float(x[0,-1]),1/13,places=6)
        self.assertEqual(float(x[1,-1]),0.)

    def test_invalid_padding_and_constant_scores(self):
        mask = torch.tensor([[True,False],[True,True]])
        q = torch.full((2,2,3),.4)
        q[0,1] = float('nan')
        scale = scale_from_rows(variances(q, mask))
        torch.testing.assert_close(scale,torch.full((3,),.02))
        z = fuse(torch.zeros(2,2),q,mask,torch.full((2,3),1/3),scale)
        self.assertTrue(torch.isneginf(z[0,1]))
        self.assertTrue((z[mask]==0).all())
        with self.assertRaises(ValueError):
            variances(q,~torch.ones_like(mask))

    def test_agent_restore_and_intervention(self):
        # Different initialization at load time must not change the frozen reference.
        ck = dict(heads=self.m.predictors.state_dict(),scale=[.03,.05,.08])
        with torch.no_grad():
            self.m.gate[-1].bias.copy_(torch.tensor([.3,.4,.1]))
        ctx = torch.randn(4,self.m.gate[0].in_features)
        with tempfile.TemporaryDirectory() as tmp, patch.object(train_e,'folder',return_value=Path(tmp)), \
                patch.object(train_e,'settings',return_value={'arm':'E5'}), \
                patch.object(train_e,'load_public_checkpoint',return_value=(copy.deepcopy(self.m.base),{})):
            train_e.save(Path(tmp)/'policy_0010.pt',dict(update=10,config={'arm':'E5'},
                gate=self.m.gate.state_dict(),anchor=self.m.anchor.state_dict(),actor=self.m.base.actor.state_dict()))
            agent,_ = train_e.load_agent('E5',1,10,ck,'E5')
            torch.testing.assert_close(agent.model.scale, self.m.scale)
            torch.testing.assert_close(agent.model.mix(self.state,ctx),self.m.mix(self.state,ctx))
            ablated,_ = train_e.load_agent('prior',1,10,ck,'E5')
            self.assertTrue(ablated.prior_only)
            torch.testing.assert_close(ablated.model.mix(self.state,ctx,prior_only=True),phase_prior(self.state))

    def test_first_step_gradient_and_finite_differences(self):
        ctx = torch.randn(4,self.m.gate[0].in_features)
        mask = torch.ones(4,3,dtype=torch.bool)
        grad = gradient_check(self.m,ctx,self.state,probes(mask,45),mask,
                              torch.zeros(4,3),torch.tensor([0,1,1,2]),self.m.scale)
        self.assertGreater(grad['parameters']['0.weight']['l2'],0)
        self.assertTrue(all(p.grad is None for p in self.m.parameters()))

    def test_full_forward_prior_and_gradients(self):
        tiles = torch.zeros(4,34,21)
        tiles[:,:13,0] = tiles[:,:13,20] = .25
        actions = torch.eye(3,85).repeat(4,1,1)
        mask = torch.ones(4,3,dtype=torch.bool)
        batch = tiles,self.state,actions,mask
        baseline = copy.deepcopy(self.m)
        baseline.arm = 'E4'
        scores, weights = self.m(*batch)
        torch.testing.assert_close(scores,baseline(*batch)[0])
        torch.testing.assert_close(weights,phase_prior(self.state))
        g = torch.autograd.grad(scores[:,0].sum(), self.m.gate[0].weight)[0]
        self.assertTrue(torch.isfinite(g).all() and g.norm()>0)
        self.assertFalse(any(p.requires_grad for p in self.m.anchor.parameters()))
