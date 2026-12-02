import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Categorical, kl_divergence

import v6_guarded_update as guarded


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))


def tiny_dist(model, items, device):
    return Categorical(logits=model.logits.expand(len(items), -1))


class GuardTests(unittest.TestCase):
    def test_masked_categorical_kl_is_finite(self):
        p=Categorical(logits=torch.tensor([[0., -float('inf'), 1.]]))
        q=Categorical(logits=torch.tensor([[1., -float('inf'), 0.]]))
        self.assertTrue(torch.isfinite(kl_divergence(p,q)).all())

    def test_rejected_update_restores_model_and_optimizer(self):
        model=TinyPolicy(); opt=torch.optim.Adam(model.parameters(),lr=1.)
        trajectories=[([(None,0,-math.log(2))]*16,1.), ([(None,1,-math.log(2))]*16,-1.)]
        with patch.object(guarded,'dist_for',tiny_dist):
            result=guarded.guarded_update(model,opt,trajectories,'cpu',2,1,np.random.default_rng(3),1e-8)
        self.assertTrue(result['rejected'])
        self.assertTrue(torch.equal(model.logits.detach(),torch.zeros(2)))
        self.assertEqual(len(opt.state),0)


if __name__=='__main__': unittest.main()
