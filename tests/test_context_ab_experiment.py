"""Protocol/commands/statistics tests: no training or complete games are run."""
import contextlib
import copy
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import context_ab_experiment as experiment
import prepare_context_sampling as prep
from tests.test_context_sampling import temporary_directory


def protocol():
    return dict(training=copy.deepcopy(experiment.TRAINING), data='data', labels='labels', plan='plan',
        frozen_inputs=dict(v5_frozen=dict(path='v5.pth', sha256='hash')),
        execution_order=[dict(arm=arm, seed=seed, name=experiment.model_name(arm, seed))
                         for i, seed in enumerate(experiment.TRAIN_SEEDS)
                         for arm in (('A', 'B') if i % 2 == 0 else ('B', 'A'))])


class CommandTests(unittest.TestCase):
    def test_six_commands_match_except_seed_arm_output(self):
        p = protocol()
        normalized = []
        for entry in p['execution_order']:
            cmd = experiment.training_command(Path('run'), p, entry)
            args = dict(zip(cmd[2::2], cmd[3::2]))
            self.assertEqual(args['--lr'], '3e-05')
            self.assertEqual(args['--schedule'], 'constant')
            self.assertEqual(args['--pipeline'], 'indexed')
            self.assertEqual(args['--device'], 'cuda')
            self.assertNotIn('--evaluate-test', cmd)
            self.assertEqual(args['--seed'], str(entry['seed']))
            for key in ('--seed', '--index-arm', '--output'): args.pop(key)
            normalized.append(args)
        self.assertTrue(all(row == normalized[0] for row in normalized))
        self.assertEqual([e['arm'] for e in p['execution_order']], ['A', 'B', 'B', 'A', 'A', 'B'])

    def test_dry_run_never_executes_or_writes_training(self):
        with temporary_directory() as root, patch.object(experiment, 'load_protocol', return_value=(root, protocol())), \
             patch.object(experiment.subprocess, 'run', side_effect=AssertionError('must not train')) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            experiment.train(root, dry_run=True)
            run.assert_not_called()
            self.assertFalse((root/'training').exists())

    def test_invalid_pair_and_unregistered_seed_fail(self):
        for arm, seed in (('C', 20261025), ('A', 12)):
            with self.assertRaises(ValueError): experiment.model_name(arm, seed)

    def test_protocol_checksum_rejects_manual_edit(self):
        with temporary_directory() as root:
            experiment.write_protocol(root, dict(test='original'))
            prep.write_json(root/'protocol.json', dict(test='changed'))
            with self.assertRaisesRegex(ValueError, 'hash changed'): experiment.load_protocol(root)

    def test_existing_snapshot_cannot_adopt_wrong_model_set(self):
        with temporary_directory() as root:
            p = protocol(); p['evaluation'] = dict(models=['v5_frozen', 'A_seed20261025'])
            prep.write_json(root/'models.json', dict(wrong=dict(path='missing', sha256='x')))
            with self.assertRaisesRegex(ValueError, 'identities differ'): experiment.freeze_models(root, p)

    def test_worker_initializes_named_models_including_baseline(self):
        previous = experiment.pair.ARMS
        try:
            checkpoints = dict(v5_frozen='v5', A_seed20261025='a', B_seed20261025='b', opponent='op')
            with patch.object(experiment.pair, 'initialize') as init:
                experiment.initialize_evaluation(checkpoints, 1, 'full')
                init.assert_called_once_with(checkpoints, 1, 'full')
                self.assertEqual(experiment.pair.ARMS, ('v5_frozen', 'A_seed20261025', 'B_seed20261025'))
        finally:
            experiment.pair.ARMS = previous


class StatisticsTests(unittest.TestCase):
    def test_zero_and_constant_effects(self):
        values = np.zeros((3, 8, 2, 2))
        result = experiment.crossed_intervals(values, 1000, 42)
        self.assertEqual(result['combined']['mean_rank'], dict(estimate=0., ci95=[0., 0.]))
        values[..., 0] = -.2; values[..., 1] = 1000
        result = experiment.crossed_intervals(values, 1000, 42)
        self.assertAlmostEqual(result['combined']['mean_rank']['estimate'], -.2)
        np.testing.assert_allclose(result['combined']['mean_rank']['ci95'], [-.2, -.2])
        self.assertAlmostEqual(result['per_training_seed'][0]['mean_rank'], -.2)
        self.assertEqual(result['per_training_seed'][0]['mean_score'], 1000.)

    def test_training_seed_variation_is_not_pooled_as_independent_games(self):
        values = np.zeros((3, 16, 2, 2))
        values[:, :, :, 0] = np.array([-1., 0., 1.])[:, None, None]
        result = experiment.crossed_intervals(values, 4000, 7)
        lo, hi = result['combined']['mean_rank']['ci95']
        self.assertLess(lo, 0); self.assertGreater(hi, 0)
        conditional = experiment.crossed_intervals(np.zeros_like(values), 1000, 7)
        self.assertEqual(conditional['combined']['mean_rank']['ci95'], [0., 0.])

    def test_paired_pools_keep_interaction_and_determinism(self):
        values = np.zeros((3, 8, 2, 2))
        values[:, :, 0, 0] = -.1; values[:, :, 1, 0] = -.3
        a = experiment.crossed_intervals(values, 1000, 9)
        self.assertAlmostEqual(a['interaction_v4_minus_defensive']['mean_rank']['estimate'], -.2)
        self.assertEqual(a, experiment.crossed_intervals(values, 1000, 9))

    def test_invalid_axes_nonfinite_and_insufficient_resamples(self):
        for values, repeats in ((np.zeros((1, 8, 2, 2)), 1000), (np.zeros((3, 1, 2, 2)), 1000),
                                (np.zeros((3, 8, 3, 2)), 1000), (np.full((3, 8, 2, 2), np.nan), 1000),
                                (np.zeros((3, 8, 2, 2)), 10)):
            with self.assertRaises(ValueError): experiment.crossed_intervals(values, repeats)

    def rows(self):
        return {pool: {'model': [dict(seed=seed, seat=seat, rank=seat+1, score=25000+seat, rounds=8)
                                for seed in (101, 103) for seat in range(4)]} for pool in experiment.POOLS}

    def test_matrix_is_seat_paired_and_rejects_missing_duplicates(self):
        rows = self.rows()
        result = experiment.aligned_matrix(rows, 'model', [101, 103])
        self.assertEqual(result.shape, (2, 2, 2))
        np.testing.assert_allclose(result[..., 0], 2.5)
        rows['defensive']['model'].pop()
        with self.assertRaises(ValueError): experiment.aligned_matrix(rows, 'model', [101, 103])
        rows = self.rows(); rows['defensive']['model'][0] = rows['defensive']['model'][1]
        with self.assertRaises(ValueError): experiment.aligned_matrix(rows, 'model', [101, 103])

    def test_bad_match_rows_do_not_enter_statistics(self):
        for key, value in (('rank', 0), ('score', float('nan')), ('rounds', 0)):
            rows = self.rows(); rows['defensive']['model'][0][key] = value
            with self.assertRaises(ValueError): experiment.aligned_matrix(rows, 'model', [101, 103])

    def test_opposite_training_effects_remain_visible(self):
        values = np.zeros((3, 8, 2, 2))
        values[:, :, :, 0] = np.array([-.3, .1, .2])[:, None, None]
        result = experiment.crossed_intervals(values, 1000, 17)
        self.assertEqual(len(result['per_training_seed']), 3)
        np.testing.assert_allclose([r['mean_rank'] for r in result['per_training_seed']], [-.3, .1, .2])


if __name__ == '__main__':
    unittest.main()
