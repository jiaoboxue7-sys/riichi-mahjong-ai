import copy
import math
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from full_policy import FullGamePolicy
from tenhou_pipeline import ShardCache, array_batches, validate_shard
from train_tenhou_imitation import batches, permute_suits, score
from v4_statistics import SCHEMA, aligned, cluster_ratio, validate_predictions, validate_manifest_coverage, sha256
from compare_runs import mcnemar_exact


def fixture(n=7, count=4):
    rng = np.random.default_rng(33)
    counts = np.arange(n) % count + 1
    offsets = np.concatenate(([0], counts.cumsum()))
    actions = rng.normal(size=(offsets[-1], 85)).astype(np.float32)
    actions[:, :12] = 0
    actions[:, 0] = 1
    return dict(tiles=rng.random((n, 34, 20)).astype(np.float16),
                global_state=rng.random((n, 32)).astype(np.float16), actions=actions,
                offsets=offsets, labels=np.zeros(n, dtype=np.int64), kinds=np.zeros(n, dtype=np.int64))


def prediction():
    return dict(game_id=np.array(['a', 'a', 'b']), decision=np.array([0, 1, 0]),
                label=np.array([0, 0, 0]), pred_index=np.array([0, 1, 0]),
                kind=np.zeros(3, dtype=int), pred_kind=np.zeros(3, dtype=int),
                candidate_sha=np.array(['x', 'y', 'z']), candidate_count=np.array([2, 2, 2]), date=np.array(['d', 'd', 'd']),
                exact=np.array([True, False, True]), loss=np.ones(3),
                metadata=np.asarray(json.dumps(dict(schema=SCHEMA, manifest_sha256='m', checkpoint_sha256='h', split='validation',
                                                      encoding='e', class_weights=[1]*12))))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.root = Path(self.directory.name)
        (self.root/'shards').mkdir()
        self.records = []
        for i in range(9):
            record = dict(id=str(i))
            self.records.append(record)
            np.savez_compressed(self.root/'shards'/(str(i)+'.npz'), **fixture(n=1 if i == 8 else 7))

    def tearDown(self):
        self.directory.cleanup()

    def compare_batches(self, rng_a=None, rng_b=None):
        old = batches(self.root, self.records, rng_a, batch_size=13)
        new = array_batches(self.root, self.records, rng_b, batch_size=13)
        count = 0
        for a, b in zip(old, new, strict=True):
            for x, y in zip((*a[0], *a[1:]), (*b[0], *b[1:]), strict=True):
                self.assertTrue(torch.equal(x, y))
            if rng_a is not None:
                pa, pb = rng_a.permutation(3), rng_b.permutation(3)
                np.testing.assert_array_equal(pa, pb)
                for x, y in zip(permute_suits(a[0], pa), permute_suits(b[0], pb)):
                    self.assertTrue(torch.equal(x, y))
            count += len(a[1])
        self.assertEqual(count, 57)

    def test_order_partial_batch_and_group(self):
        self.compare_batches()

    def test_shuffled_rng_interleaved_with_augmentation(self):
        self.compare_batches(np.random.default_rng(20261020), np.random.default_rng(20261020))

    def test_identities_unique_and_complete(self):
        ids = [key for *_, keys in array_batches(self.root, self.records, identities=True) for key in keys]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 57)

    def test_large_candidates(self):
        np.savez_compressed(self.root/'shards/0.npz', **fixture(n=70, count=70))
        first = next(array_batches(self.root, self.records[:1]))
        self.assertEqual(first[0][2].shape, (70, 70, 85))

    def test_empty_split(self):
        with self.assertRaisesRegex(ValueError, 'Empty split'):
            list(array_batches(self.root, []))
        with self.assertRaisesRegex(ValueError, 'empty split'):
            score(None, self.root, [], torch.ones(12))

    def test_duplicate_match(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            list(array_batches(self.root, self.records*2))

    def test_missing_and_corrupt_shard(self):
        with self.assertRaises(FileNotFoundError):
            list(array_batches(self.root, [dict(id='missing')]))
        (self.root/'shards/0.npz').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            list(array_batches(self.root, self.records[:1]))

    def test_invalid_offsets_and_label(self):
        data = fixture()
        data['labels'][0] = 99
        with self.assertRaisesRegex(ValueError, 'Label'):
            validate_shard(data)
        data = fixture()
        data['offsets'][1] = -1
        with self.assertRaisesRegex(ValueError, 'offsets'):
            validate_shard(data)

    def test_zero_sample_shard(self):
        np.savez_compressed(self.root/'shards/0.npz', **fixture(n=0))
        with self.assertRaisesRegex(ValueError, 'No samples'):
            list(array_batches(self.root, self.records[:1]))

    def test_hash_and_cache_invalidation_budget(self):
        cache = ShardCache(1024**2)
        old = cache.get(self.root, self.records[0])
        self.assertIs(old, cache.get(self.root, self.records[0]))
        changed = fixture()
        changed['global_state'][0, 0] = .75
        np.savez_compressed(self.root/'shards/0.npz', **changed)
        self.assertIsNot(old, cache.get(self.root, self.records[0]))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            cache.get(self.root, dict(id='0', shard_sha256='wrong'))
        self.assertLessEqual(cache.bytes, cache.max_bytes)
        cache.clear()
        self.assertEqual(cache.bytes, 0)
        tiny = ShardCache(0)
        tiny.get(self.root, self.records[0])
        self.assertEqual(tiny.bytes, 0)

    def test_memory_retry_keeps_samples_tensors_and_rng(self):
        reference_rng = np.random.default_rng(17)
        reference = list(array_batches(self.root, self.records, reference_rng,
                                       batch_size=13, identities=True))
        cache = ShardCache(1024**2)
        actual_rng = np.random.default_rng(17)
        original_zeros = np.zeros
        calls = 0

        def fail_third_batch(shape, *args, **kwargs):
            nonlocal calls
            if isinstance(shape, tuple) and len(shape) == 3 and shape[-1] == 85:
                calls += 1
                if calls == 3:
                    raise MemoryError('injected padded-action allocation failure')
            return original_zeros(shape, *args, **kwargs)

        with patch('tenhou_pipeline.np.zeros', side_effect=fail_third_batch), \
                self.assertWarnsRegex(RuntimeWarning, 'cleared and disabled'):
            actual = list(array_batches(self.root, self.records, actual_rng,
                                        batch_size=13, cache=cache, identities=True))
        self.assertEqual(cache.bytes, 0)
        self.assertEqual(cache.max_bytes, 0)
        self.assertEqual(len(reference), len(actual))
        for expected, recovered in zip(reference, actual, strict=True):
            self.assertEqual(expected[3], recovered[3])
            for a, b in zip((*expected[0], *expected[1:3]),
                            (*recovered[0], *recovered[1:3]), strict=True):
                self.assertTrue(torch.equal(a, b))
        np.testing.assert_array_equal(reference_rng.permutation(20), actual_rng.permutation(20))

    def test_memory_retry_without_cache_and_persistent_failure(self):
        cache = ShardCache(0)
        original_get = cache.get
        attempts = 0

        def fail_once(root, record):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise MemoryError('injected shard decompression failure')
            return original_get(root, record)

        with patch.object(cache, 'get', side_effect=fail_once), self.assertWarns(RuntimeWarning):
            recovered = list(array_batches(self.root, self.records[:1], cache=cache))
        self.assertEqual(attempts, 2)
        self.assertEqual(len(recovered[0][1]), 7)
        with patch.object(cache, 'get', side_effect=MemoryError('still exhausted')) as get, \
                self.assertWarns(RuntimeWarning), \
                self.assertRaisesRegex(MemoryError, 'even with shard cache disabled'):
            list(array_batches(self.root, self.records[:1], cache=cache))
        self.assertEqual(get.call_count, 2)

    def test_optimizer_equivalence(self):
        torch.manual_seed(9)
        a = FullGamePolicy(use_local_patterns=True)
        b = copy.deepcopy(a)
        oa, ob = [torch.optim.AdamW(m.parameters(), lr=.0003) for m in (a, b)]
        for ba, bb in zip(batches(self.root, self.records, batch_size=13),
                          array_batches(self.root, self.records, batch_size=13), strict=True):
            for model, optimizer, batch in ((a, oa, ba), (b, ob, bb)):
                logits, _ = model(*batch[0])
                loss = torch.nn.functional.cross_entropy(logits, batch[1])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            for pa, pb in zip(a.parameters(), b.parameters()):
                if pa.grad is not None:
                    self.assertTrue(torch.equal(pa.grad, pb.grad))
                self.assertTrue(torch.equal(pa, pb))


class StatisticsTests(unittest.TestCase):
    def test_manifest_rejects_identically_truncated_dumps(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory)
            path = root/'dataset_manifest.json'
            path.write_text(json.dumps({'games': [dict(id='a', split='validation', label_counts={'discard': 2}),
                                                  dict(id='b', split='validation', label_counts={'discard': 2})]}), 'utf-8')
            data = prediction()
            meta = json.loads(str(data['metadata'].item()))
            meta['manifest_sha256'] = sha256(path)
            data['metadata'] = np.asarray(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'Missing/extra decisions'):
                validate_manifest_coverage(data, root, 'validation')

    def test_identity_self_comparison(self):
        a = prediction()
        aligned(a, copy.deepcopy(a))

    def test_rejects_missing_legacy_duplicate_reorder_and_corruption(self):
        a = prediction()
        for key in ('metadata', 'label', 'candidate_sha'):
            b = copy.deepcopy(a)
            del b[key]
            with self.assertRaises(ValueError):
                aligned(a, b)
        for key in ('candidate_sha', 'kind', 'game_id', 'decision', 'date'):
            b = copy.deepcopy(a)
            b[key][0] = 9 if b[key].dtype.kind in 'iu' else 'q'
            with self.assertRaises(ValueError):
                aligned(a, b)
        b = copy.deepcopy(a)
        b['decision'][1] = 0
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_predictions(b)
        b = copy.deepcopy(a)
        b['label'][1] = 1
        with self.assertRaises(ValueError):
            aligned(a, b)
        for field in ('manifest_sha256', 'split', 'encoding', 'class_weights'):
            b = copy.deepcopy(a)
            meta = json.loads(str(b['metadata'].item()))
            meta[field] = 'different'
            b['metadata'] = np.asarray(json.dumps(meta))
            with self.assertRaises(ValueError):
                aligned(a, b)

    def test_cluster_denominators_and_action_weighting(self):
        groups = np.array(['a', 'b', 'b'])
        # Cluster a denominator 1, cluster b denominator 4, not equal cluster weight.
        an, ad = np.array([1., 0, 0]), np.array([1., 2, 2])
        bn, bd = np.array([0., 2, 2]), ad.copy()
        row = cluster_ratio(an, ad, bn, bd, groups, repeats=1000, seed=1)
        self.assertAlmostEqual(row['difference'], .6)
        self.assertEqual(row['ci95'], [-1., 1.])
        zero = cluster_ratio(an, ad, an, ad, groups, repeats=50)
        self.assertEqual(zero['ci95'], [0., 0.])

    def test_single_date_and_zero_denominators(self):
        row = cluster_ratio(np.ones(3), np.ones(3), np.ones(3), np.ones(3), np.array(['d']*3), repeats=20)
        self.assertIsNone(row['ci95'])
        row = cluster_ratio(np.array([1., 0]), np.array([1., 0]), np.array([1., 0]),
                            np.array([1., 0]), np.array(['a', 'b']), repeats=100)
        self.assertLess(row['valid_repeats'], 100)
        with self.assertRaises(ValueError):
            cluster_ratio(np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2), np.array(['a', 'b']))

    def test_mcnemar_no_discordance_small_and_large(self):
        self.assertEqual(mcnemar_exact(0, 0)['p_value'], 1.)
        self.assertEqual(mcnemar_exact(0, 3)['p_value'], .25)
        self.assertEqual(mcnemar_exact(3, 0)['p_value'], .25)
        self.assertTrue(math.isfinite(mcnemar_exact(1397, 2780)['p_value']))
        with self.assertRaises(ValueError):
            mcnemar_exact(-1, 2)


if __name__ == '__main__':
    unittest.main()
