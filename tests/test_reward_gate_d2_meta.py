"""CPU-only checks with synthetic states. No games or experiment files are needed."""
import copy
import unittest

import numpy as np
import torch

from full_policy import Encoded
from reward_gate_d2 import _standardize, make_gate, meta_gate_step
from reward_gate_meta import RewardGate, meta_gate_step as original_step
from train_v6_rl import dist_for
from v6_public_policy import PublicContextPolicy
from v6_value_update import PublicValue


def synthetic_games(model):
    games = []
    for i, length in enumerate((1, 2, 3, 5, 6, 7)):
        traj, ends = [], []
        for j in range(length):
            features = np.zeros(46, np.float32)
            features[0] = i / 6
            features[32 + i % 4] = features[37] = 1
            features[36] = j / 7
            actions = np.eye(2, 85, dtype=np.float32)
            state = Encoded(np.zeros((34, 21), np.float32), features, actions, (0, 1))
            action = (i+j) % 2
            with torch.no_grad():
                logp = float(dist_for(model, [state], 'cpu').log_prob(torch.tensor([action])).item())
            traj.append((state, action, logp))
            ends.append((j-3) / 4)
        games.append((traj, (i-2.5)/3, ends))
    return games


class GateD2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(51)

    def test_private_initialization_rng(self):
        reference = RewardGate(46)
        expected = torch.get_rng_state()
        for random_output in (False, True):
            torch.manual_seed(51)
            gate = make_gate(46, random_output, 78)
            self.assertTrue(torch.equal(expected, torch.get_rng_state()))
            for name, p in gate.named_parameters():
                differs = not torch.equal(p, reference.state_dict()[name])
                self.assertEqual(differs, random_output and name == 'layers.4.weight')

    def test_equal_game_mass_and_differentiable_scale(self):
        adv = torch.tensor([.2, -.7, .5], dtype=torch.double, requires_grad=True)
        weights = torch.tensor([1., .5, .5], dtype=torch.double)
        norm, mass = _standardize(adv, weights)
        self.assertAlmostEqual(float(mass[0]), .5)
        self.assertAlmostEqual(float((mass * norm).sum().detach()), 0.)
        self.assertAlmostEqual(float((mass * norm.square()).sum().detach()), 1.)
        self.assertTrue(torch.autograd.gradcheck(lambda a: _standardize(a, weights)[0], (adv,)))
        const = torch.ones(3, requires_grad=True)
        z, _ = _standardize(const, weights.float())
        self.assertTrue(torch.equal(z, torch.zeros_like(z)))
        self.assertTrue(torch.isfinite(torch.autograd.grad(z[0], const)[0]).all())

    def test_original_step_parity_and_normalized_gradients(self):
        model = PublicContextPolicy(width=16, num_layers=1, num_heads=2).eval()
        critic = PublicValue()
        games = synthetic_games(model)
        gate = make_gate(46, True, 111)
        before = copy.deepcopy(model.state_dict())
        results = []
        for fn, kwargs in [(original_step, {}), (meta_gate_step, {}), (meta_gate_step, {'normalize': True})]:
            current = copy.deepcopy(gate)
            rng = np.random.default_rng(1234)
            optim = torch.optim.Adam(current.parameters(), lr=.001, eps=1e-10)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                metrics = fn(model, critic, current, optim, games, 'cpu', rng, sample_per_game=4, **kwargs)
            results.append((metrics, current, rng.random()))
        for k, v in results[0][0].items():
            self.assertEqual(v, results[1][0][k])
        for p, q in zip(results[0][1].parameters(), results[1][1].parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
        for metrics, _, draw in results[1:]:
            self.assertEqual(draw, results[0][2])
            for key in ('hidden1', 'hidden2', 'output'):
                self.assertGreater(metrics['layer_grad_norms'][key], 0.)
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))

    def test_invalid_inputs(self):
        for options in ({'sample_per_game': 0}, {'inner_lr': float('nan')}, {'normalize': True}):
            with self.assertRaises(ValueError):
                meta_gate_step(None, None, None, None, [], 'cpu', np.random.default_rng(2), **options)


if __name__ == '__main__':
    unittest.main()
