import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from env_adapter import MatchAdapter
from reward_gate_meta import RewardGate, meta_gate_step
from train_reward_gate_d import adapt_targets, load_state, save_state
from train_v6_rl import dist_for
from v6_public_context import encode_public, GLOBAL_SIZE
from v6_public_policy import PublicContextPolicy
from v6_value_update import PublicValue
from v6_round_reward_update import value_update


class RewardGateTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)
        game = MatchAdapter(12345)
        self.state = next(encode_public(v) for v in game.views().values() if len(v.candidates) > 1)
        self.model = PublicContextPolicy(width=16, num_layers=1, num_heads=2).eval()
        self.critic = PublicValue()
        self.gate = RewardGate(GLOBAL_SIZE)
        self.optim = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.voptim = torch.optim.Adam(self.critic.parameters(), lr=0.001)
        self.goptim = torch.optim.Adam(self.gate.parameters(), lr=0.001)
        self.rng = np.random.default_rng(123)

    def trajectories(self):
        with torch.no_grad():
            d = dist_for(self.model, [self.state], 'cpu')
            logs = d.log_prob(torch.tensor([0])).item(), d.log_prob(torch.tensor([1])).item()
        return [([(self.state, i % 2, logs[i % 2])], float(i - 1.5), [float(1.5 - i)]) for i in range(4)]

    def test_meta_gradient_and_target_mixture(self):
        trajectories = self.trajectories()
        adjusted, alphas = adapt_targets(self.gate, trajectories, 'cpu')
        np.testing.assert_allclose(alphas, 0.5)
        for (_, final, ends), (_, _, original) in zip(adjusted, trajectories, strict=True):
            self.assertAlmostEqual(0.5 * (final + ends[0]), 0.5 * (final + original[0]))
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            metrics = meta_gate_step(self.model, self.critic, self.gate, self.goptim,
                                     trajectories, 'cpu', self.rng, sample_per_game=1)
        self.assertGreater(metrics['gate_grad_norm'], 0)
        _, after = adapt_targets(self.gate, trajectories, 'cpu')
        self.assertFalse(np.allclose(alphas, after, atol=1e-7))

    def test_meta_then_guarded_ppo_update(self):
        trajectories = self.trajectories() * 4
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            meta_gate_step(self.model, self.critic, self.gate, self.goptim,
                           trajectories, 'cpu', self.rng, sample_per_game=1)
        targets, _ = adapt_targets(self.gate, trajectories, 'cpu')
        result = value_update(self.model, self.optim, self.critic, self.voptim,
                              targets, 'cpu', 32, self.rng, 0.1)
        self.assertFalse(result['rejected'])
        self.assertEqual(result['decisions'], 16)

    def test_resume_restores_gate_optimizer_and_random_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.pt'
            manifest = {'test': True}
            save_state(path, self.model, self.optim, self.critic, self.voptim, self.gate, self.goptim,
                       self.rng, [{'update': 1}], manifest)
            expected = self.rng.random()
            before = [p.detach().clone() for p in self.gate.parameters()]
            with torch.no_grad():
                for p in self.gate.parameters(): p.add_(3)
            history = load_state(path, self.model, self.optim, self.critic, self.voptim, self.gate,
                                 self.goptim, self.rng, manifest)
            self.assertEqual(history, [{'update': 1}])
            self.assertEqual(self.rng.random(), expected)
            for a, b in zip(before, self.gate.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))
            with self.assertRaises(ValueError):
                load_state(path, self.model, self.optim, self.critic, self.voptim, self.gate,
                           self.goptim, self.rng, {'test': False})


if __name__ == '__main__':
    unittest.main()
