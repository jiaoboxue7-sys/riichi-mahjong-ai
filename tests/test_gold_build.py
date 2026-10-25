import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import build_gold_dataset as bg
from full_policy import Encoded


def game_id(date, suffix='00a9'):
    return f'{date}21gm-{suffix}-0000-3acbacc9'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class IntersectionTests(unittest.TestCase):
    def test_zero_and_nonzero_intersection(self):
        existing = {'dates': {'20260101'}, 'ids': {game_id('20260101')}, 'raw_sha256': {'r1'}}
        games = [{'id': game_id('20260201'), 'sha256': 'r2'}]
        self.assertFalse(any(bg.audit_intersection(games, existing).values()))
        overlap = bg.audit_intersection([{'id': game_id('20260101'), 'sha256': 'r1'}], existing)
        self.assertEqual(overlap['dates'], [{'id': game_id('20260101'), 'date': '20260101'}])
        self.assertEqual(overlap['ids'], [game_id('20260101')])
        self.assertEqual(overlap['raw_sha256'], [game_id('20260101')])


def fake_replay(path):
    samples = []
    for _ in range(3):
        samples.append(Encoded(np.zeros((34, 20), np.float32), np.zeros((32,), np.float32),
                               np.zeros((2, 85), np.float32), ()))
    return samples, [0, 1, 0], ['discard', 'discard', 'discard'], [{'scores': [25000] * 4, 'riichi_sticks': 0}]


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.existing = Path(self.tmp.name) / 'existing'
        self.existing.mkdir()
        (self.existing / 'dataset_manifest.json').write_text(
            json.dumps({'date_split': {}, 'games': []}), encoding='utf-8')
        (self.root / 'raw').mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write_gold_manifest(self, ids):
        games = []
        for game in ids:
            raw = (self.root / 'raw' / (game + '.xml'))
            raw.write_bytes(b'<x/>')
            games.append({'id': game, 'sha256': sha(raw.read_bytes()), 'source': 'mock'})
        (self.root / 'manifest.json').write_text(json.dumps({'games': games}), encoding='utf-8')

    def test_build_all_test_only(self):
        ids = [game_id('20260101', s) for s in ('00a9', '00a8', '00b8')]
        self.write_gold_manifest(ids)
        argv = ['build_gold_dataset.py', '--directory', str(self.root), '--existing', str(self.existing),
                '--min-games', '3', '--min-dates', '1']
        with mock.patch.object(sys, 'argv', argv), mock.patch.object(bg, 'replay_game', fake_replay):
            bg.main()
        manifest = json.loads((self.root / 'dataset_manifest.json').read_text(encoding='utf-8'))
        self.assertEqual({g['split'] for g in manifest['games']}, {'test'})
        self.assertEqual(manifest['summary']['train']['games'], 0)
        self.assertEqual(manifest['summary']['validation']['games'], 0)
        self.assertEqual(manifest['summary']['test']['games'], 3)
        audit = json.loads((self.root / 'gold_audit.json').read_text(encoding='utf-8'))
        self.assertTrue(audit['intersection_is_zero'])
        self.assertEqual(audit['per_day'], {'20260101': 3})

    def test_duplicate_id_fails(self):
        ids = [game_id('20260101'), game_id('20260101')]
        self.write_gold_manifest(ids)
        argv = ['build_gold_dataset.py', '--directory', str(self.root), '--existing', str(self.existing),
                '--min-games', '3', '--min-dates', '1']
        with mock.patch.object(sys, 'argv', argv):
            with self.assertRaises(SystemExit) as context:
                bg.main()
            self.assertNotEqual(context.exception.code, 0)

    def test_intersection_fails_before_build(self):
        # existing dataset already owns this date -> must abort before writing shards
        (self.existing / 'dataset_manifest.json').write_text(
            json.dumps({'date_split': {'20260101': 'test'},
                        'games': [{'id': game_id('20260101'), 'raw_sha256': 'r'}]}), encoding='utf-8')
        ids = [game_id('20260101')]
        self.write_gold_manifest(ids)
        argv = ['build_gold_dataset.py', '--directory', str(self.root), '--existing', str(self.existing),
                '--min-games', '3', '--min-dates', '1']
        with mock.patch.object(sys, 'argv', argv):
            with self.assertRaises(SystemExit):
                bg.main()
        self.assertFalse((self.root / 'shards').exists())

    def test_insufficient_count_nonzero_exit(self):
        ids = [game_id('20260101')]
        self.write_gold_manifest(ids)
        argv = ['build_gold_dataset.py', '--directory', str(self.root), '--existing', str(self.existing),
                '--min-games', '3', '--min-dates', '1']
        with mock.patch.object(sys, 'argv', argv), mock.patch.object(bg, 'replay_game', fake_replay):
            with self.assertRaises(SystemExit) as context:
                bg.main()
            self.assertEqual(context.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
