"""Normal, boundary and invalid-input checks; no games and no training."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import evaluate_frozen_pair as evaluation


def make_rows(seeds, rank, score):
    return [dict(seed=s, seat=p, rounds=10, wins=2, deal_ins=1, rank=rank, score=score)
            for s in seeds for p in range(4)]


class PairedStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.seeds = [10, 104739]
        self.rows = {'v4_B': make_rows(self.seeds, 3, 20000),
                     'v5': make_rows(self.seeds, 2, 30000)}

    def test_two_seed_boundary_and_constant_paired_effect(self):
        result = evaluation.paired_statistics(self.rows, self.seeds, 1000, 7)
        self.assertEqual(result['independent_seed_clusters'], 2)
        self.assertEqual(result['v5_minus_v4_B']['mean_rank'], dict(estimate=-1., ci95=[-1., -1.]))
        self.assertEqual(result['v5_minus_v4_B']['mean_score'], dict(estimate=10000., ci95=[10000., 10000.]))
        self.assertEqual(result['absolute']['v5']['mean_point_change_from_25000']['estimate'], 5000.)

    def test_pairing_is_independent_of_row_order(self):
        first = evaluation.paired_statistics(self.rows, self.seeds, 1000, 7)
        self.rows['v5'].reverse()
        self.assertEqual(first, evaluation.paired_statistics(self.rows, self.seeds, 1000, 7))

    def test_bootstrap_resamples_whole_paired_seeds(self):
        for arm in evaluation.ARMS:
            for row in self.rows[arm]:
                row['score'] += 10000 if row['seed'] == self.seeds[1] else 0
        result = evaluation.paired_statistics(self.rows, self.seeds, 1000, 7)
        self.assertLess(result['absolute']['v5']['mean_score']['ci95'][0],
                        result['absolute']['v5']['mean_score']['ci95'][1])
        self.assertEqual(result['v5_minus_v4_B']['mean_score']['ci95'], [10000., 10000.])

    def test_missing_duplicate_and_unpaired_rows_rejected(self):
        for variant in ('missing', 'duplicate', 'unpaired'):
            rows = {k: [dict(r) for r in v] for k, v in self.rows.items()}
            if variant == 'missing':
                rows['v5'].pop()
            elif variant == 'duplicate':
                rows['v5'][0] = dict(rows['v5'][1])
            else:
                rows['v5'][0]['seed'] = 999
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                evaluation.paired_statistics(rows, self.seeds, 1000, 7)

    def test_invalid_seed_counts_and_statistics(self):
        for seeds, repeats in (([10], 1000), ([10, 10], 1000), (self.seeds, 999)):
            with self.assertRaises(ValueError):
                evaluation.paired_statistics(self.rows, seeds, repeats, 7)
        for field, value in (('rank', 5), ('rounds', 0), ('score', float('nan'))):
            rows = {k: [dict(r) for r in v] for k, v in self.rows.items()}
            rows['v5'][0][field] = value
            with self.assertRaises(ValueError):
                evaluation.paired_statistics(rows, self.seeds, 1000, 7)


class FrozenExecutionTests(unittest.TestCase):
    def test_full_policy_opponent_loader_and_frozen_models(self):
        checkpoints = dict(v5='v5.pth', v4_B='v4.pth', opponent='v4.pth')
        try:
            with patch.object(evaluation, 'FullPolicyAgent') as full, patch.object(evaluation, 'DefensiveAgent') as defensive:
                agents = [MagicMock(), MagicMock(), MagicMock()]
                full.side_effect = agents
                evaluation.initialize(checkpoints, 1, 'full')
                self.assertEqual(full.call_count, 3)
                self.assertEqual(full.call_args.kwargs['checkpoint'], 'v4.pth')
                defensive.assert_not_called()
                for agent in agents:
                    agent.model.eval.return_value.requires_grad_.assert_called_once_with(False)
        finally:
            evaluation.AGENTS.clear()

    def test_defensive_default_stays_compatible_and_unknown_kind_rejected(self):
        checkpoints = dict(v5='v5.pth', v4_B='v4.pth', opponent='defensive.pth')
        try:
            with patch.object(evaluation, 'FullPolicyAgent') as full, patch.object(evaluation, 'DefensiveAgent') as defensive:
                evaluation.initialize(checkpoints, 1)
                self.assertEqual(full.call_count, 2)
                defensive.assert_called_once_with(checkpoint='defensive.pth')
            with self.assertRaises(ValueError):
                evaluation.initialize(checkpoints, 1, 'invalid')
        finally:
            evaluation.AGENTS.clear()

    def test_identical_v4b_opponents_reuse_exact_control_snapshot(self):
        with tempfile.TemporaryDirectory(dir=evaluation.ROOT) as folder:
            folder = Path(folder)
            v4b, v5 = folder/'v4.pth', folder/'v5.pth'
            v4b.write_bytes(b'v4-control')
            v5.write_bytes(b'v5-candidate')
            frozen = folder/'frozen'
            frozen.mkdir()
            metadata = evaluation.freeze_checkpoints(v4b, v5, v4b, 'full', frozen)
            self.assertEqual(metadata['opponent'], metadata['v4_B'])
            self.assertEqual(len(list(frozen.glob('*.pth'))), 2)

    def test_routes_candidate_and_three_neural_opponents(self):
        candidate, opponent = object(), object()
        record = dict(seed=10, completed=True, result=dict(completed=True, rounds=8,
                      wins=[0]*4, deal_in_rounds=[0]*4, ranks=[1, 2, 3, 4], scores=[25000]*4))
        with patch.dict(evaluation.AGENTS, v5=candidate, opponent=opponent):
            with patch.object(evaluation, 'run_match', return_value=record) as play:
                for seat in range(4):
                    evaluation.play_one(('v5', 10, seat, 'unused.json'))
                    agents = play.call_args.args[1]
                    self.assertIs(agents[seat], candidate)
                    self.assertEqual(sum(a is opponent for a in agents.values()), 3)

    def test_snapshot_does_not_follow_later_source_updates_or_overwrite(self):
        with tempfile.TemporaryDirectory(dir=evaluation.ROOT) as folder:
            source, target = Path(folder)/'source.pth', Path(folder)/'frozen.pth'
            source.write_bytes(b'original')
            metadata = evaluation.snapshot(source, target)
            source.write_bytes(b'updated')
            self.assertEqual(target.read_bytes(), b'original')
            self.assertEqual(metadata['sha256'], evaluation.sha(target))
            with self.assertRaises(FileExistsError):
                evaluation.snapshot(source, target)

    def test_cli_boundary_and_failure_paths(self):
        with tempfile.TemporaryDirectory(dir=evaluation.ROOT) as folder:
            source, output = Path(folder)/'source.pth', Path(folder)/'out'
            source.write_bytes(b'checkpoint')
            base = ['--v5', str(source), '--v4b', str(source), '--opponent', str(source), '--out', str(output)]
            self.assertEqual(evaluation.parse_args(base + ['--seeds', '2']).seeds, 2)
            for extra in (['--seeds', '1'], ['--workers', '0'], ['--gap', '0'],
                          ['--bootstrap', '10'], ['--bootstrap-seed', '-1'],
                          ['--seed-base', str(2**32)]):
                with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    evaluation.parse_args(base + extra)
            output.mkdir()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluation.parse_args(base)
            source.unlink()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluation.parse_args(base)

    def test_cross_seed_duplicates_detected_but_paired_reuse_allowed(self):
        event = dict(type='start_kyoku', tehais=[[i] for i in range(4)], dora_marker=9)
        same_seed = evaluation.audit_round_reuse([(1, [event]), (1, [event])])
        self.assertEqual(same_seed['cross_seed_reused_start_layouts'], 0)
        cross_seed = evaluation.audit_round_reuse([(1, [event]), (2, [event])])
        self.assertEqual(cross_seed['cross_seed_reused_start_layouts'], 1)


if __name__ == '__main__':
    unittest.main()
