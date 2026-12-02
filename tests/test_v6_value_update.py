import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.distributions import Categorical
import v6_value_update as value
from train_v6_value import save_state, restore_state

class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))

class TinyValue(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.))

def dist(model, items, device):
    return Categorical(logits=model.logits.expand(len(items), -1))

def prediction(model, items, device):
    return model.weight.expand(len(items))

class ValueTests(unittest.TestCase):
    def test_public_value_dimensions_and_zero_initialization(self):
        net=value.PublicValue()
        result=net(torch.zeros(3,34,21),torch.zeros(3,46))
        self.assertEqual(result.shape,(3,))
        self.assertTrue(torch.equal(result,torch.zeros(3)))

    def test_value_learning_and_rejection(self):
        for limit in (1e-10, 100.):
            actor=TinyPolicy(); critic=TinyValue()
            ao=torch.optim.Adam(actor.parameters(),lr=.1)
            vo=torch.optim.Adam(critic.parameters(),lr=.1)
            trajectories=[([(None,0,-math.log(2))]*8,1.), ([(None,1,-math.log(2))]*8,-1.), ([(None,0,-math.log(2))]*8,1.)]
            with patch.object(value,'dist_for',dist), patch.object(value,'value_for',prediction), patch('v6_guarded_update.dist_for',dist):
                result=value.value_update(actor,ao,critic,vo,trajectories,'cpu',4,np.random.default_rng(3),limit)
            if limit < 1:
                self.assertTrue(result['rejected'])
                self.assertEqual(float(critic.weight),0.)
                self.assertEqual(len(ao.state),0)
                self.assertEqual(len(vo.state),0)
                self.assertTrue(torch.equal(actor.logits,torch.zeros(2)))
            else:
                self.assertFalse(result['rejected'])
                self.assertGreater(float(critic.weight),0.)
                self.assertTrue(np.isfinite(result['value_loss_mean']))

    def test_resume_value_and_optimizer(self):
        actor=TinyPolicy(); critic=TinyValue()
        ao=torch.optim.Adam(actor.parameters(),lr=.1); vo=torch.optim.Adam(critic.parameters(),lr=.1)
        (critic.weight-1).square().backward(); vo.step()
        rng=np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'state.pt'
            save_state(path,actor,ao,critic,vo,rng,[{'update':1}],{'id':1})
            expected=critic.weight.detach().clone()
            with torch.no_grad(): critic.weight.fill_(99.)
            history=restore_state(path,actor,ao,critic,vo,rng,{'id':1},'cpu')
            self.assertTrue(torch.equal(critic.weight,expected))
            self.assertEqual(history,[{'update':1}])
            self.assertTrue(vo.state)

if __name__=='__main__': unittest.main()
