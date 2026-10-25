"""Routing, aggregation, boundary and invalid-input checks without training."""
import unittest
from unittest.mock import patch

from tenhou_diag.scripts import frozen_neural_eval as evaluation


class FrozenEvaluationTests(unittest.TestCase):
    def test_normal_aggregation(self):
        rows = [dict(seed=1, seat=0, rounds=10, wins=3, deal_ins=1, rank=1, score=40000),
                dict(seed=1, seat=1, rounds=20, wins=4, deal_ins=0, rank=4, score=10000)]
        report = evaluation.aggregate(rows)
        self.assertAlmostEqual(report['win_rate'], 7 / 30)
        self.assertEqual(report['mean_rank'], 2.5)
        self.assertEqual(report['last_rate'], .5)

    def test_frozen_opponent_routing_for_all_seats(self):
        candidate, opponent = object(), object()
        with patch.dict(evaluation.AGENTS, old_192=candidate, opponent=opponent):
            with patch.object(evaluation, 'run_match') as play:
                for seat in range(4):
                    evaluation.play_one(('old_192', 1, seat, 'unused.json'))
                    agents = play.call_args.args[1]
                    self.assertIs(agents[seat], candidate)
                    self.assertEqual(sum(a is opponent for a in agents.values()), 3)

    def test_minimum_valid_seed_count(self):
        self.assertEqual(evaluation.parse_args(['--seeds', '2', '--workers', '1']).seeds, 2)

    def test_invalid_arguments(self):
        for args in (['--seeds', '0'], ['--seeds', '1'], ['--gap', '0'], ['--workers', '0']):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                evaluation.parse_args(args)

    def test_empty_duplicate_and_zero_rounds_rejected(self):
        row = dict(seed=1, seat=0, rounds=0, wins=0, deal_ins=0, rank=1, score=25000)
        for rows in ([], [row], [row, row]):
            with self.assertRaises(ValueError):
                evaluation.aggregate(rows)

    def test_incomplete_record_rejected(self):
        with self.assertRaises(ValueError):
            evaluation.row_from_record(dict(seed=1, completed=False), 1, 0)


if __name__ == '__main__':
    unittest.main()
