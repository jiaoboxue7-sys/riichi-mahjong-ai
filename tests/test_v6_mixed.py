import copy
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from train_v6_mixed import opponent_assignment, restore_state, save_state


class MixedTrainingTests(unittest.TestCase):
    def test_assignments_are_deterministic_and_exclude_learner(self):
        for seat in range(4):
            first=opponent_assignment('mixed',910000000,seat)
            self.assertEqual(first,opponent_assignment('mixed',910000000,seat))
            self.assertEqual(set(first),set(range(4))-{seat})
            self.assertTrue(set(first.values()) <= {'mortal','baseline_v6','historical_v6'})
            self.assertEqual(set(opponent_assignment('mortal',910000000,seat).values()),{'mortal'})

    def test_checkpoint_restores_weights_optimizer_and_rng(self):
        model=torch.nn.Linear(2,1)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
        # A synthetic update establishes optimizer state; no project model is trained.
        model(torch.ones(1,2)).sum().backward(); optimizer.step(); optimizer.zero_grad()
        rng=np.random.default_rng(42); torch.manual_seed(9); random.seed(7)
        expected_weights=copy.deepcopy(model.state_dict())
        expected_optimizer=copy.deepcopy(optimizer.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.pt'; manifest={'id':'synthetic'}
            save_state(path,model,optimizer,rng,[{'update':1}],manifest)
            expected=(rng.random(),torch.rand(1),random.random())
            with torch.no_grad(): model.weight.zero_()
            optimizer.param_groups[0]['lr']=.5
            self.assertEqual(restore_state(path,model,optimizer,rng,manifest,'cpu'),[{'update':1}])
            self.assertTrue(all(torch.equal(model.state_dict()[k],v) for k,v in expected_weights.items()))
            self.assertEqual(optimizer.param_groups[0]['lr'],expected_optimizer['param_groups'][0]['lr'])
            self.assertEqual(rng.random(),expected[0]); self.assertTrue(torch.equal(torch.rand(1),expected[1]))
            self.assertEqual(random.random(),expected[2])
            with self.assertRaises(ValueError): restore_state(path,model,optimizer,rng,{'id':'different'},'cpu')


if __name__=='__main__': unittest.main()
