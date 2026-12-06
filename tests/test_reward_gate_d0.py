import unittest
from unittest.mock import patch

import train_reward_gate_d0 as control


class ControlTests(unittest.TestCase):
    def test_shadow_gate_cannot_change_ppo_inputs(self):
        rng = object()
        state = (None,) * 6 + (rng,)
        config = dict(device='cpu', settings=dict(batch_size=32, target_kl=.01),
                      gate=dict(meta_inner_lr=.0003, samples_per_game=8))
        batch = [([object()], -1., [.25])]
        with patch.object(control.d, 'meta_gate_step', return_value={'alpha_mean': .92}) as meta, \
             patch.object(control.d, 'value_update', return_value={'rejected': False}) as ppo:
            metrics = control.update_batch(state, batch, config)
            self.assertIs(meta.call_args.args[-1], rng)
            self.assertIs(ppo.call_args.args[-2], rng)
            self.assertIs(ppo.call_args.args[4], batch)
            self.assertEqual(metrics['alpha_mean'], .5)
            self.assertEqual(metrics['gate_meta']['alpha_mean'], .92)
            ppo.return_value = {'rejected': True}
            with self.assertRaisesRegex(RuntimeError, 'KL guard'):
                control.update_batch(state, batch, config)

    def test_first_batch_stops_on_last_game_mismatch(self):
        trace = dict(seed=1, completed=True, actions=[1], learner_seat=1, opponents={}, result={})
        with patch.object(control, 'read', side_effect=[trace]*31 + [dict(trace, actions=[2])]):
            with self.assertRaisesRegex(ValueError, 'actions'):
                control.verify_batch()

    def test_incomplete_run_cannot_evaluate(self):
        with patch.object(control, 'read', return_value=[]), patch.object(control.subprocess, 'run') as run:
            with self.assertRaisesRegex(ValueError, '40 matched updates'):
                control.evaluate({})
            run.assert_not_called()

    def test_history_boundary_and_rejected_or_wrong_alpha(self):
        control.check_history([], fixed=True)
        games = [dict(seed=control.SEED+i, replay_verified=True) for i in range(16)]
        metrics = dict(alpha_mean=.5, alpha_max=.5, alpha_min=.5, rejected=False)
        history = [dict(update=1, games=games, metrics=metrics)]
        control.check_history(history, fixed=True)
        for bad in (dict(rejected=True), dict(alpha_min=.49)):
            with self.assertRaises(ValueError):
                control.check_history([dict(history[0], metrics={**metrics, **bad})], fixed=True)

    def test_check_only(self):
        with patch('sys.argv', ['d0', '--check']), patch.object(control, 'preflight', return_value=({}, {})), \
             patch.object(control, 'train') as train, patch.object(control, 'evaluate') as evaluate:
            control.main()
            train.assert_not_called()
            evaluate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
