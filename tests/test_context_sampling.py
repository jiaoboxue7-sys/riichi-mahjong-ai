"""Synthetic tests only: no training, model loading, or policy matches."""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import prepare_context_sampling as prep


@contextlib.contextmanager
def temporary_directory():
    # Keep test writes inside the declared workspace, including on sandboxed Windows.
    with tempfile.TemporaryDirectory(prefix='.context_test_', dir=prep.ROOT) as temporary:
        root = Path(temporary).resolve()
        if root.parent != prep.ROOT.resolve():
            raise ValueError('Test directory escaped workspace')
        yield root


def view(**changes):
    fields = dict(player_id=0, melds=((), (), (), ()), meld_opened=((), (), (), ()),
                  candidates=tuple(SimpleNamespace(kind=k) for k in ('chi', 'pass')),
                  riichi_declared=(False,)*4, scores=(25000,)*4, round_wind=0, kyoku_number=1)
    fields.update(changes)
    return SimpleNamespace(**fields)


def shard(n):
    actions = np.zeros((2*n, 85), dtype=np.float16)
    actions[::2, 0] = 1
    actions[1::2, 7] = 1
    return dict(tiles=np.zeros((n, 34, 20), dtype=np.float16),
                global_state=np.zeros((n, 32), dtype=np.float16), actions=actions,
                offsets=np.arange(n+1, dtype=np.int64)*2,
                labels=np.zeros(n, dtype=np.int16), kinds=np.zeros(n, dtype=np.uint8))


class PublicMarkerTests(unittest.TestCase):
    def test_persistent_public_kyoku_survives_missing_start_event(self):
        from env_adapter import public_kyoku_number
        obs = SimpleNamespace(kyoku_index=2)
        self.assertEqual(public_kyoku_number(obs, []), 3)
        self.assertEqual(public_kyoku_number(obs, [dict(type='dahai', actor=0)]), 3)
        self.assertEqual(public_kyoku_number(SimpleNamespace(kyoku_index=3), []), 4)

    def test_start_event_and_persistent_round_agree(self):
        from env_adapter import public_kyoku_number
        self.assertEqual(public_kyoku_number(SimpleNamespace(kyoku_index=1), [dict(type='start_kyoku', kyoku=2)]), 2)
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            public_kyoku_number(SimpleNamespace(kyoku_index=1), [dict(type='start_kyoku', kyoku=1)])

    def test_missing_or_invalid_kyoku_fails_instead_of_defaulting_to_one(self):
        from env_adapter import public_kyoku_number
        for index in (None, -1, 4, 1.5, True):
            with self.subTest(index=index), self.assertRaises(ValueError):
                public_kyoku_number(SimpleNamespace(kyoku_index=index), [])

    def test_three_flags_and_intersection(self):
        v = view(melds=((), ((1, 2, 3),), (), ()), meld_opened=((), (True,), (), ()),
                 round_wind=1, kyoku_number=3, scores=(20000, 30000, 25000, 25000))
        result = prep.mark_view(v, (0, 1))
        self.assertEqual(result['flags'], 7)
        self.assertEqual(result['open_unriichi_opponents'], 1)
        self.assertEqual(result['gap_to_rank_ahead'], 5000)

    def test_concealed_kan_and_self_open_do_not_mark_opponent(self):
        v = view(melds=(((1, 2, 3),), ((4, 5, 6, 7),), (), ()),
                 meld_opened=((True,), (False,), (), ()))
        self.assertEqual(prep.mark_view(v, (0, 1))['flags'], 1)

    def test_riichi_opponent_excluded_from_open_unriichi(self):
        v = view(melds=((), ((1, 2, 3),), (), ()), meld_opened=((), (True,), (), ()),
                 riichi_declared=(False, True, False, False))
        result = prep.mark_view(v, (0, 1))
        self.assertEqual(result['flags'], 1)
        self.assertEqual(result['riichi_opponents'], 1)

    def test_call_requires_retained_pass_and_chi_or_pon(self):
        self.assertEqual(prep.mark_view(view(), (0,))['flags'], 0)
        v = view(candidates=(SimpleNamespace(kind='ron'), SimpleNamespace(kind='pass')))
        self.assertEqual(prep.mark_view(v, (0, 1))['flags'], 0)

    def test_late_context_boundary(self):
        for wind, kyoku, expected in ((0, 4, 1), (1, 2, 1), (1, 3, 5), (1, 4, 5), (2, 1, 5)):
            with self.subTest(wind=wind, kyoku=kyoku):
                self.assertEqual(prep.mark_view(view(round_wind=wind, kyoku_number=kyoku), (0, 1))['flags'], expected)

    def test_invalid_public_metadata_fails(self):
        for invalid in (view(meld_opened=()), view(kyoku_number=0), view(round_wind=4),
                        view(melds=(((1, 2, 3),), (), (), ()))):
            with self.assertRaises(ValueError):
                prep.mark_view(invalid, (0, 1))
        with self.assertRaises(ValueError):
            prep.mark_view(view(), (99,))

    def test_overlap_counts_are_not_added_as_disjoint(self):
        counts = np.zeros((12, 8), dtype=int)
        counts[0] = np.arange(8)
        result = prep.describe_counts(counts)
        self.assertEqual(result['samples'], 28)
        self.assertEqual(result['critical_union'], 28)
        self.assertEqual(result['layer_counts']['call_pass'], 16)
        self.assertEqual(result['pairwise_intersections']['call_pass&open_unriichi_threat'], 10)
        self.assertEqual(result['triple_intersection'], 7)
        self.assertIsNone(prep.describe_counts(np.zeros((12, 8)))['layer_fractions']['call_pass'])


class IndexTests(unittest.TestCase):
    def setUp(self):
        # Four date/class buckets; each contains all seven critical cells and background.
        self.flags = np.tile(np.repeat(np.arange(8, dtype=np.uint8), 40), 4)
        self.kinds = np.repeat(np.array([0, 7, 0, 7], dtype=np.uint8), 320)
        self.dates = np.repeat(np.array([0, 0, 1, 1], dtype=np.uint16), 320)
        self.a = np.random.default_rng(123).permutation(len(self.flags))

    def sample(self, **kwargs):
        return prep.balanced_indices(self.a, self.kinds, self.flags, self.dates,
                                     np.random.default_rng(2026), **kwargs)

    def test_sampling_fairness_capacity_and_balanced_quotas(self):
        b, allocation = self.sample()
        np.testing.assert_array_equal(self.kinds[self.a], self.kinds[b])
        np.testing.assert_array_equal(self.dates[self.a], self.dates[b])
        self.assertEqual(len(b), len(self.a))
        self.assertLessEqual(np.bincount(b).max(), 3)
        for cell in allocation:
            self.assertEqual(cell['allocated_boost'], 96)
            self.assertEqual(sum(cell['quotas']), 96)
            self.assertLessEqual(max(cell['quotas']) - min(cell['quotas']), 1)
        b2, _ = self.sample()
        np.testing.assert_array_equal(b, b2)
        audit = prep.schedule_audit(b, self.kinds, self.flags)
        self.assertLessEqual(audit['exposure_ess'], len(b))

    def test_zero_boost_sparse_cells_and_repeat_one_fall_back(self):
        for kwargs in ({'ratio': 0}, {'minimum': 41}, {'max_repeat': 1}):
            b, records = self.sample(**kwargs)
            np.testing.assert_array_equal(b, self.a)
            self.assertEqual(sum(r['allocated_boost'] for r in records), 0)
        self.flags[:] = 0
        b, _ = self.sample()
        np.testing.assert_array_equal(b, self.a)

    def test_errors_reject_invalid_configuration_and_duplicate_ids(self):
        for kwargs in ({'ratio': 1}, {'ratio': -.1}, {'minimum': 0}, {'max_repeat': 0}):
            with self.assertRaises(ValueError):
                self.sample(**kwargs)
        self.a[0] = self.a[1]
        with self.assertRaises(ValueError):
            self.sample()

    def test_capped_quotas_and_capacity_shortage(self):
        rng = np.random.default_rng(9)
        quotas = prep.capped_quotas([1, 100, 2], 30, rng)
        np.testing.assert_array_equal(quotas, [1, 27, 2])
        self.assertEqual(prep.capped_quotas([], 0, rng).size, 0)
        with self.assertRaises(ValueError):
            prep.capped_quotas([1], 2, rng)

    def test_a_matches_actual_array_pipeline_rng_for_two_epochs(self):
        from tenhou_pipeline import array_batches
        with temporary_directory() as temporary:
            root = Path(temporary)
            (root/'shards').mkdir()
            records, offsets = [], [0]
            for i in range(17):
                identifier, n = f'g{i}', i % 3 + 2
                np.savez_compressed(root/'shards'/f'{identifier}.npz', **shard(n))
                records.append(dict(id=identifier))
                offsets.append(offsets[-1] + n)
            lookup = {r['id']: i for i, r in enumerate(records)}
            actual_rng, planned_rng = np.random.default_rng(51), np.random.default_rng(51)
            for _ in range(2):
                ids, sizes, suits = [], [], []
                for *_, identities in array_batches(root, records, actual_rng, batch_size=5, identities=True):
                    ids.extend(offsets[lookup[g]]+local for g, local in identities)
                    sizes.append(len(identities))
                    suits.append(actual_rng.permutation(3))
                planned = prep.base_epoch(np.asarray(offsets), planned_rng, 5)
                for actual, expected in zip((ids, sizes, suits), planned):
                    np.testing.assert_array_equal(actual, expected)

    def test_invalid_batch_offsets(self):
        for offsets, size in (([0], 1), ([0, 0], 1), ([0, 3], 0)):
            with self.assertRaises(ValueError):
                prep.base_epoch(np.array(offsets), np.random.default_rng(1), size)


class CorpusTests(unittest.TestCase):
    def replay_case(self, root, duplicate=False):
        data = root/'corpus'
        (data/'raw').mkdir(parents=True)
        (data/'shards').mkdir()
        identifier = '20260101-replay'
        raw, archive = data/'raw'/f'{identifier}.xml', data/'shards'/f'{identifier}.npz'
        raw.write_text('<synthetic/>', encoding='utf-8')
        arrays = shard(2)
        if not duplicate:
            arrays['tiles'][1, 0, 0] = .25
        np.savez_compressed(archive, **arrays)
        record = dict(id=identifier, samples=2, raw_sha256=prep.sha(raw),
                      shard_sha256=prep.sha(archive), round_audit=[])
        items = [SimpleNamespace(tiles=arrays['tiles'][i], global_state=arrays['global_state'][i],
                                 actions=arrays['actions'][2*i:2*i+2], indices=(0, 1)) for i in range(2)]
        return data, record, items

    def test_replay_restores_original_indices_after_response_reordering(self):
        with temporary_directory() as root:
            data, record, items = self.replay_case(root)
            def replay(_path, sample_encoder, sample_observer):
                for i in (1, 0):
                    sample_observer(None, view(kyoku_number=i+1), items[i], 0, 'discard')
                return items[::-1], [0, 0], ['discard']*2, []
            with patch('tenhou_replay.replay_game', side_effect=replay):
                result = prep.label_game((data, record, root/'sidecar.npz'))
            self.assertEqual(result['reordered_decisions'], 2)
            with np.load(root/'sidecar.npz', allow_pickle=False) as sidecar:
                np.testing.assert_array_equal(sidecar['kyoku'], [1, 2])
                np.testing.assert_array_equal(sidecar['replay_order_index'], [1, 0])

    def test_replay_rejects_unmatched_content(self):
        with temporary_directory() as root:
            data, record, items = self.replay_case(root)
            items[0].tiles = items[0].tiles.copy()
            items[0].tiles[1, 1] = 1
            def replay(_path, sample_encoder, sample_observer):
                sample_observer(None, view(), items[0], 0, 'discard')
            with patch('tenhou_replay.replay_game', side_effect=replay):
                with self.assertRaisesRegex(ValueError, 'no unused exact'):
                    prep.label_game((data, record, root/'sidecar.npz'))
            self.assertFalse((root/'sidecar.npz').exists())

    def test_duplicate_content_with_different_public_context_fails(self):
        with temporary_directory() as root:
            data, record, items = self.replay_case(root, duplicate=True)
            def replay(_path, sample_encoder, sample_observer):
                sample_observer(None, view(), items[0], 0, 'discard')
                sample_observer(None, view(round_wind=1, kyoku_number=3), items[1], 0, 'discard')
            with patch('tenhou_replay.replay_game', side_effect=replay):
                with self.assertRaisesRegex(ValueError, 'ambiguous public context'):
                    prep.label_game((data, record, root/'sidecar.npz'))

    def make_labels(self, root):
        data, labels = root/'data', root/'labels'
        data.mkdir(); labels.mkdir(); (labels/'sidecars').mkdir()
        record = dict(id='20260101-test', split='train', samples=8, raw_sha256='raw', shard_sha256='shard')
        # Holdouts deliberately have no raw/shard files: the planner must never open them.
        original = dict(schema='tenhou-observable-decisions-v1', date_split={'20260101': 'train'},
                        games=[record, dict(id='20261001-validation', split='validation'),
                               dict(id='20261010-test', split='test')])
        prep.write_json(data/'dataset_manifest.json', original)
        sidecar = labels/'sidecars'/'train.npz'
        np.savez_compressed(sidecar, decision_index=np.arange(8), kinds=np.zeros(8, dtype=np.uint8),
                            flags=np.arange(8, dtype=np.uint8),
                            round_wind=np.array([0]*4 + [1]*4, dtype=np.uint8),
                            kyoku=np.array([1]*4 + [3]*4, dtype=np.uint8))
        manifest = dict(schema=prep.SCHEMA, completed=True, source_data=str(data),
                        source_manifest_sha256=prep.sha(data/'dataset_manifest.json'),
                        games=[dict(id=record['id'], date='20260101', split='train', samples=8,
                                    source_shard_sha256='shard', source_raw_sha256='raw', replay_identity_verified=True,
                                    sidecar='train.npz', sidecar_sha256=prep.sha(sidecar))])
        prep.write_json(labels/'manifest.json', manifest)
        return data, labels, manifest

    def test_index_plan_uses_only_training_labels_and_never_loads_checkpoint(self):
        with temporary_directory() as temporary:
            root = Path(temporary)
            data, labels, manifest = self.make_labels(root)
            checkpoint = root/'not_a_model.pth'
            checkpoint.write_bytes(b'opaque bytes only; cannot be loaded as a model')
            report = root/'reference.json'
            prep.write_json(report, dict(config=dict(dataset_manifest_sha256=manifest['source_manifest_sha256'],
                            class_weights={kind: 1 for kind in prep.KINDS})))
            args = SimpleNamespace(labels=labels, reference_report=report, checkpoint=checkpoint,
                out=root/'plan', seeds=[1, 2], epochs=2, batch_size=3, boost_ratio=.3,
                min_cell=1, max_repeat=3, save_indices=True)
            with contextlib.redirect_stdout(io.StringIO()):
                prep.plan(args)
            result = prep.read_json(args.out/'protocol.json')
            self.assertTrue(result['completed'])
            self.assertFalse(result['training'])
            self.assertEqual(len(result['dry_run_audits']), 4)
            self.assertEqual(result['initial_checkpoint_sha256'], prep.sha(checkpoint))
            with self.assertRaises(ValueError):
                prep.new_output(args.out)

    def test_bad_source_hash_or_sidecar_hash_fails(self):
        with temporary_directory() as temporary:
            root = Path(temporary)
            data, labels, manifest = self.make_labels(root)
            (labels/'sidecars'/'train.npz').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                prep.load_index(labels)
            (data/'dataset_manifest.json').write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'manifest hash changed'):
                prep.load_index(labels)

    def test_old_sidecar_schema_is_rejected(self):
        with temporary_directory() as root:
            _, labels, manifest = self.make_labels(root)
            manifest['schema'] = 'train-public-contexts-v1'
            prep.write_json(labels/'manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'regenerate labels'):
                prep.load_index(labels)

    def test_missing_training_split_or_unsafe_id_fails(self):
        with temporary_directory() as temporary:
            root = Path(temporary)
            prep.write_json(root/'dataset_manifest.json', dict(schema='tenhou-observable-decisions-v1', games=[]))
            with self.assertRaisesRegex(ValueError, 'No training games'):
                prep.training_records(root)
            prep.write_json(root/'dataset_manifest.json', dict(schema='tenhou-observable-decisions-v1',
                            games=[dict(id='../bad', split='train')]))
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                prep.training_records(root)


if __name__ == '__main__':
    unittest.main()
