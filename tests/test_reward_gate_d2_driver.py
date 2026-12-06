"""Exercise D2 on synthetic decisions only. Never call rollout or the evaluator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_reward_gate_d2 as study
from full_policy import Encoded
from train_v6_rl import dist_for
from v6_public_policy import PublicContextPolicy


class DriverTests(unittest.TestCase):
    def test_nested_draws_preserve_shuffle(self):
        old = np.random.default_rng(9)
        shared = np.random.default_rng(9)
        new = study.NestedSampler(shared, 0)
        np.testing.assert_array_equal(old.permutation(16), new.permutation(16))
        for n in [1, 7, 8, 9, 31, 32, 33, 200]:
            baseline = old.choice(n, min(n, 8), replace=False)
            samples = new.choice(n, min(n, 32), replace=False)
            self.assertEqual(len(set(samples)), min(n, 32))
            np.testing.assert_array_equal(samples[:8], baseline)
        np.testing.assert_array_equal(old.permutation(300), shared.permutation(300))
        with self.assertRaises(ValueError):
            new.choice(50, 10)

    def test_screen_never_extends_an_arm(self):
        with patch.object(study, 'run') as run, patch.object(study, 'validate_run'), \
             patch.object(study, 'validate_report'), patch.object(study, 'summary'), \
             patch.object(Path, 'exists', return_value=False):
            study.screen({})
            self.assertEqual(run.call_args_list[0].args, ('train_reward_gate_d0.py', '--train', '--evaluate'))
            self.assertEqual([call.args[1:] for call in run.call_args_list[1:]],
                             [('pilot', arm) for arm in 'ABCN'])

    def test_missing_pilot(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(study, 'output', return_value=Path(temp)/'new'):
            with self.assertRaisesRegex(ValueError, 'pilot'):
                study.train(dict(arm='B', gate={}), {}, 40)

    def test_controlled_update_and_resume(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        model = PublicContextPolicy(width=16, num_layers=1, num_heads=2).eval()
        critic = study.d.PublicValue()
        gate = study.make_gate(46, True, 19)
        state = (model, torch.optim.AdamW(model.parameters(), lr=2e-6),
                 critic, torch.optim.AdamW(critic.parameters(), lr=1e-4), gate,
                 torch.optim.Adam(gate.parameters(), eps=1e-10), np.random.default_rng(5))
        trajectories = []
        for i in range(4):
            features = np.zeros(46, np.float32)
            features[12+i%2] = 1
            features[32+i] = features[37] = 1
            features[0] = i/4
            enc = Encoded(np.zeros((34, 21), np.float32), features, np.eye(2, 85, dtype=np.float32), (0, 1))
            with torch.no_grad():
                logp = dist_for(model, [enc], 'cpu').log_prob(torch.tensor([i%2])).item()
            trajectories.append(([(enc, i%2, logp)]*9, float(i%2), [.1*i]*9))
        base = dict(gate=dict(meta_inner_lr=.0003), code_sha256={}, fixed_alpha=.5,
                    settings=dict(batch_size=32, target_kl=.01), device='cpu')
        manifest = study.make_manifest(base, 'N')
        self.assertNotIn('fixed_alpha', manifest)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            probe = study.save_probe(out, trajectories, gate, 'cpu')
            metrics = study.update_batch(state, trajectories, manifest, 0, probe)
            json.dumps(metrics, allow_nan=False)
            self.assertEqual(metrics['alpha_count'], 36)
            self.assertEqual(metrics['gate_adam']['layers.0.weight']['eps'], 1e-10)
            history = [dict(metrics=metrics)]
            path = out/'state.pt'
            study.d.save_state(path, *state, history, manifest)
            expected = state[-1].random()
            restored = study.d.load_state(path, *state, manifest)
            self.assertEqual(expected, state[-1].random())
            self.assertEqual(study.load_probe(out, restored)[2], probe[2])
            with self.assertRaisesRegex(ValueError, 'Resume'):
                study.d.load_state(path, *state, study.make_manifest(base, 'C'))
            (out/'probe.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'panel'):
                study.load_probe(out, restored)
