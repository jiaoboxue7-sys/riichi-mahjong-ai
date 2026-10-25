import copy
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch

from build_tenhou_dataset import save_shard, temporal_splits
from env_adapter import ROOT, player_view, tenhou_rule
from full_policy import collate, encode
from tenhou_replay import prepare_round, replay_round, split_rounds
from train_tenhou_imitation import load_shard, permute_suits, shard_items
from tests.fixture_tools import find_action, rigged_env, ron_fixture
from riichienv import RiichiEnv


def synthetic_round(triple=False):
    """Create an owned XML fixture from an independently scored real engine hand."""
    if triple:
        env, observations = ron_fixture(players=3, mode='4p-red-single')
    else:
        env, observations = rigged_env({1: '123m456p789s5551z', 2: '456m789p123s6661z'},
                                      draw='1z', mode='4p-red-single')
    indicator = env.dora_indicators[0]
    draw = env.drawn_tile
    hands = env.hands
    hands[0].remove(draw)
    init = ET.Element('INIT', seed=f'0,0,0,0,0,{indicator}', ten='250,250,250,250', oya='0',
                      **{f'hai{i}': ','.join(map(str, h)) for i, h in enumerate(hands)})
    events = [init, ET.Element('T'+str(draw)), ET.Element('D'+str(draw))]
    observations = env.step({0: find_action(observations[0], 'discard', 27)})
    choices = {pid: find_action(obs, 'ron' if triple or pid == 1 else 'pass') for pid, obs in observations.items()}
    env.step(choices)
    after = env.scores()
    sc = ','.join(str(value) for score in after for value in (250, (score-25000)//100))
    if triple:
        events.append(ET.Element('RYUUKYOKU', type='ron3', sc=sc, owari='0,0,0,0,0,0,0,0'))
    else:
        events.append(ET.Element('AGARI', who='1', fromWho='0', machi=str(draw),
                                 doraHai=str(indicator), sc=sc, owari='0,0,0,0,0,0,0,0'))
    return events


class TenhouImitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_physical_wall_replay_and_ambiguous_pass_suppression(self):
        events = synthetic_round()
        info = prepare_round(events)
        self.assertEqual(sorted(info['wall']), list(range(136)))
        samples, labels, kinds, audit = replay_round(events)
        self.assertIn('ron', kinds)
        self.assertGreater(audit['suppressed_ambiguous_passes'], 0)
        self.assertEqual(audit['scores'][0]+audit['scores'][1]+audit['scores'][2]+audit['scores'][3], 100000)
        self.assertTrue(all(0 <= y < len(x.actions) for x, y in zip(samples, labels)))

    def test_illegal_logged_action_is_rejected_not_added_to_candidates(self):
        events = synthetic_round()
        hands = [int(t) for t in events[0].attrib['hai0'].split(',')]
        tile = next(t for t in range(136) if t not in hands and t != int(events[1].tag[1:]))
        events[2].tag = 'D'+str(tile)
        with self.assertRaisesRegex(ValueError, 'not independently legal'):
            replay_round(events)

    def test_triple_ron_abort_does_not_invent_individual_training_labels(self):
        samples, labels, kinds, audit = replay_round(synthetic_round(triple=True))
        self.assertNotIn('ron', kinds)
        self.assertEqual(audit['scores'], [25000]*4)

    def test_duplicate_physical_tiles_and_incomplete_match_are_rejected(self):
        events = synthetic_round()
        events[0].attrib['hai1'] = events[0].attrib['hai0']
        with self.assertRaisesRegex(ValueError, 'reused'):
            prepare_round(events)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            split_rounds(b'<mjloggm><GO type="169"/><INIT/></mjloggm>')

    def test_future_wall_and_opponent_hands_do_not_change_policy_input(self):
        info = prepare_round(synthetic_round())
        def observation(wall):
            env = RiichiEnv(game_mode='4p-red-single', rule=tenhou_rule(), seed=0)
            obs = env.reset(wall=wall, scores=info['scores'], honba=0, kyotaku=0, round_wind=0, oya=0)
            return encode(player_view(obs[0]))
        changed = list(info['wall'])
        changed[4], changed[8] = changed[8], changed[4]  # Opponent hands only.
        changed[60], changed[61] = changed[61], changed[60]  # Future draws only.
        a, b = observation(info['wall']), observation(changed)
        for field in ('tiles', 'global_state', 'actions'):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))

    def test_roundtrip_shard_contains_only_observable_features_and_labels(self):
        x, y, k, _ = replay_round(synthetic_round())
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory)/'game.npz'
            save_shard(path, x, y, k)
            data = load_shard(path)
            self.assertEqual(set(data), {'tiles', 'global_state', 'actions', 'offsets', 'labels', 'kinds'})
            items = list(shard_items(data))
            self.assertEqual(len(items), len(x))
            self.assertEqual([i[1] for i in items], y)
            for original, decoded in zip(x, items):
                np.testing.assert_array_equal(original.actions, decoded[0].actions)

    def test_suit_augmentation_preserves_labels_and_roundtrips(self):
        x, y, k, _ = replay_round(synthetic_round())
        inputs = collate(x)
        permutation = [2, 0, 1]
        restored = permute_suits(permute_suits(inputs, permutation), np.argsort(permutation).tolist())
        for a, b in zip(inputs, restored):
            self.assertTrue(torch.equal(a, b))

    def test_temporal_split_is_whole_match_and_separates_dates(self):
        games = [{'id': day+'00gm-example'} for day in ('20260101','20260201','20260301','20260401')]
        mapping = temporal_splits(games)
        self.assertEqual(mapping, {'20260101': 'train', '20260201': 'train',
                                   '20260301': 'validation', '20260401': 'test'})


if __name__ == '__main__':
    unittest.main()
