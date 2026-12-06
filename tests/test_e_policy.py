"""Offline, synthetic CPU checks. No optimizer steps, rollouts or new matches."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from full_policy import Encoded
from e_policy import EPolicy, heads
from e_outcomes import outcomes, split
from train_e import SEEDS, prepare, save
from train_v6_rl import dist_for
from v6_public_policy import PublicContextPolicy, collate_public


def item(n):
    state = np.zeros(46, np.float32)
    state[12] = state[32] = state[37] = 1
    return Encoded(np.zeros((34,21), np.float32), state, np.eye(n,85,dtype=np.float32), tuple(range(n)))


class ETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        self.model = EPolicy(PublicContextPolicy(16, 1, 2), heads(16), 'E3')

    def test_labels_and_double_ron(self):
        start = dict(type='start_kyoku')
        end = dict(type='end_kyoku')
        log = [start, dict(type='hora', actor=0,target=0), end, start, end, start,
               dict(type='hora',actor=1,target=0), dict(type='hora',actor=2,target=0),end]
        self.assertEqual(outcomes(log,0,4), [(1.,1.,0.),(0.,1.,0.),(0.,0.,0.)])
        with self.assertRaises(ValueError):
            outcomes(log[:-1],0,1)
        with self.assertRaises(ValueError):
            outcomes(log,0,5)

    def test_split(self):
        a,b = split()
        self.assertEqual((len(a),len(b)),(512,128))
        self.assertEqual(set(a+b), set(range(640)))
        self.assertGreater(min(SEEDS),2520000639)

    @torch.no_grad()
    def test_equal_start_mask_and_deepcopy(self):
        rows = [item(1),item(2)]
        p = dist_for(self.model, rows, 'cpu').probs
        self.assertEqual(p[0].tolist(), [1.,0.])
        fixed = copy.deepcopy(self.model)
        fixed.arm = 'E2'
        torch.testing.assert_close(p, dist_for(fixed, rows, 'cpu').probs)
        self.assertFalse(self.model.base.actor._forward_pre_hooks)
        self.assertFalse(any(v.requires_grad for v in self.model.predictors.parameters()))
        self.assertTrue(all(v.requires_grad for v in self.model.base.actor.parameters()))

    @torch.no_grad()
    def test_gate_changes_action_scores(self):
        model = self.model
        inputs = collate_public([item(2),item(2)])
        inputs[1][1,0] = 1
        model.gate[0].weight.zero_()
        model.gate[0].bias.zero_()
        model.gate[0].weight[0,0] = 2.
        model.gate[-1].weight[0,0] = 3.
        dynamic, w, _, _ = model.components(*inputs)
        equal = model.components(*inputs, equal=True)[0]
        self.assertGreater(w[1,0].item(), .9)
        torch.testing.assert_close(dynamic[0],equal[0])
        self.assertFalse(torch.allclose(dynamic[1].softmax(-1),equal[1].softmax(-1)))
        model.arm = 'global'
        self.assertTrue(torch.equal(*model.mix(inputs[1]).unbind()))

    def test_manifest_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'e'
            prepare(folder,dict(arm='E2'))
            with self.assertRaises(ValueError):
                prepare(folder,dict(arm='E3'))
            path = folder/'saved.pt'
            save(path, self.model.gate.state_dict())
            self.model.gate.load_state_dict(torch.load(path,weights_only=True))
        with self.assertRaises(ValueError):
            EPolicy(self.model.base,self.model.predictors,'unknown')
