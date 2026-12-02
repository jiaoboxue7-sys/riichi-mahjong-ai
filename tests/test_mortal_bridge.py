import unittest

from env_adapter import Candidate
from mortal_bridge import redact, select_action
from types import SimpleNamespace


class MortalBridgeTests(unittest.TestCase):
    def test_private_start_hands_and_draw_are_hidden(self):
        event = {'type': 'start_kyoku', 'tehais': [['1m'] * 13, ['2m'] * 13,
                                                  ['3m'] * 13, ['4m'] * 13]}
        result = redact(event, 2)
        self.assertEqual(result['tehais'][2], ['3m'] * 13)
        self.assertTrue(all(result['tehais'][i] == ['?'] * 13 for i in (0, 1, 3)))
        self.assertEqual(event['tehais'][0], ['1m'] * 13)
        self.assertEqual(redact({'type': 'tsumo', 'actor': 1, 'pai': '9p'}, 2)['pai'], '?')
        self.assertEqual(redact({'type': 'tsumo', 'actor': 2, 'pai': '9p'}, 2)['pai'], '9p')

    def test_legal_discard_and_pass_mapping(self):
        view = SimpleNamespace(player_id=0, candidates=(Candidate('discard', 0, ()), Candidate('pass', None, ())))
        self.assertEqual(select_action({'type': 'dahai', 'pai': '1m'}, view), 0)
        self.assertEqual(select_action({'type': 'none'}, view), 1)
        with self.assertRaises(RuntimeError):
            select_action({'type': 'dahai', 'pai': '9m'}, view)


if __name__ == '__main__':
    unittest.main()
