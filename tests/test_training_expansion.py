"""Offline tests: selection, isolation, resume integrity, and transport failures."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import expand_tenhou_training as e
import finalize_tenhou_expansion as finalizer


def game_id(date='20260102', suffix='00000001'):
    return f'{date}00gm-00a9-0000-{suffix}'


class ExpansionTests(unittest.TestCase):
    def test_quotas_sum_and_balance(self):
        q = e.date_quotas(['c', 'a', 'b'], 8)
        self.assertEqual(q, {'a': 3, 'b': 3, 'c': 2})
        self.assertEqual(sum(q.values()), 8)

    def test_single_date_and_single_position(self):
        self.assertEqual(e.date_quotas(['a'], 1), {'a': 1})
        self.assertEqual(e.evenly_spaced(list(range(5)), 1), [2])

    def test_invalid_quota_or_date_budget(self):
        for dates, count in [([], 1), (['a', 'b'], 1), (['a'], 0)]:
            with self.assertRaises(ValueError):
                e.date_quotas(dates, count)
        for count in (0, 6):
            with self.assertRaises(ValueError):
                e.evenly_spaced(list(range(5)), count)

    def test_even_spacing_distinct_with_endpoints(self):
        result = e.evenly_spaced(list(range(239)), 60)
        self.assertEqual(len(set(result)), 60)
        self.assertEqual((result[0], result[-1]), (0, 238))

    def protocol_and_record(self):
        p = {'banned_ids': ['old'], 'banned_raw_sha256': ['oldhash'],
             'banned_dates': ['20260101'], 'new_date_quotas': {'20260102': 1}}
        r = {'id': game_id(), 'raw_sha256': 'newhash', 'split': 'train',
             'samples': 2, 'label_counts': {'discard': 2}}
        return p, r

    def test_resume_records_valid(self):
        p, r = self.protocol_and_record()
        self.assertEqual(e.validate_new_records([r], p), Counter({'20260102': 1}))

    def test_duplicate_raw_and_duplicate_id_rejected(self):
        p, r = self.protocol_and_record()
        for rows in ([r, r], [dict(r, raw_sha256='oldhash')]):
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                e.validate_new_records(rows, p)

    def test_holdout_date_and_wrong_split_rejected(self):
        p, r = self.protocol_and_record()
        for row in (dict(r, id=game_id('20260101')), dict(r, split='test')):
            with self.assertRaises(ValueError):
                e.validate_new_records([row], p)

    def test_bad_counts_and_over_quota_rejected(self):
        p, r = self.protocol_and_record()
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            e.validate_new_records([dict(r, samples=3)], p)
        r2 = dict(r, id=game_id(suffix='00000002'), raw_sha256='other')
        with self.assertRaisesRegex(ValueError, 'quota exceeded'):
            e.validate_new_records([r, r2], p)

    def test_checked_copy_normal_and_tampered_resume(self):
        with tempfile.TemporaryDirectory(dir=e.ROOT / '.test_tmp') as tmp:
            source, target = Path(tmp) / 'a', Path(tmp) / 'b'
            source.write_bytes(b'abc')
            e.checked_copy(source, target, e.digest(source))
            e.checked_copy(source, target, e.digest(source))
            target.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'output file changed'):
                e.checked_copy(source, target, e.digest(source))

    def test_source_corruption_rejected_before_copy(self):
        with tempfile.TemporaryDirectory(dir=e.ROOT / '.test_tmp') as tmp:
            source, target = Path(tmp) / 'a', Path(tmp) / 'b'
            source.write_bytes(b'abc')
            with self.assertRaisesRegex(ValueError, 'Source checksum'):
                e.checked_copy(source, target, 'bad')
            self.assertFalse(target.exists())

    def test_summary_is_per_split(self):
        _, r = self.protocol_and_record()
        result = e.summarize([r, dict(r, split='validation')])
        self.assertEqual(result['train']['games'], 1)
        self.assertEqual(result['test']['samples'], 0)

    def test_transport_failure_is_bounded_and_explicit(self):
        fetcher = e.LogFetcher(0)
        with mock.patch.object(e.urllib.request, 'urlopen', side_effect=OSError('offline')) as call:
            data, error = fetcher({'id': game_id()})
        self.assertIsNone(data)
        self.assertIn('offline', error)
        self.assertEqual(call.call_count, 3)

    def test_plan_excludes_all_prior_dates_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory(dir=e.ROOT / '.test_tmp') as tmp:
            root = Path(tmp)
            base, cache, out = root / 'base', root / 'cache', root / 'output'
            base.mkdir()
            (cache / 'indices').mkdir(parents=True)
            m = {'schema': 'tenhou-observable-decisions-v1',
                 'date_split': {'20260101': 'train', '20260201': 'validation', '20260301': 'test'},
                 'games': [{'id': game_id('20260101'), 'split': 'train', 'raw_sha256': 'old'}]}
            e.write_json(base / 'dataset_manifest.json', m)
            e.write_json(base / 'manifest.json', {'games': []})
            original = e.digest(base / 'dataset_manifest.json')
            entries = []
            for date in ('20260101', '20260102', '20260103', '20260201', '20260302'):
                data = gzip.compress(f'<a href="?log={game_id(date)}">x</a>'.encode())
                name = f'scc{date}.html.gz'
                (cache / 'indices' / name).write_bytes(data)
                entries.append(f"file:'2026/{name}',size:{len(data)}")
            (cache / 'official_index_old.txt').write_text('\n'.join(entries))
            args = argparse.Namespace(base=base, directory=out, exclude=[], index_cache=cache,
                                      target_train=3, new_dates=2, delay=1., workers=1)
            with mock.patch('builtins.print'):
                e.plan(args)
            p = e.load_plan(out)
            self.assertEqual(p['new_date_quotas'], {'20260102': 1, '20260103': 1})
            self.assertEqual(e.digest(base / 'dataset_manifest.json'), original)
            self.assertFalse((out / 'dataset_manifest.json').exists())
            with self.assertRaisesRegex(ValueError, 'Output exists'):
                e.plan(args)
            (out / 'expansion_plan.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum changed'):
                e.load_plan(out)

    def test_batch_provenance_keeps_old_and_new_index_identities(self):
        base = {'index_sha256': 'old-index', 'retrieved_utc': 'old-time',
                'games': [{'id': 'old-game'}]}
        source = dict(base, games=[{'id': 'old-game'}, {'id': 'new-game'}])
        p = {'additional_index_sha256': 'new-index', 'retrieval_batches': [{'role': 'base'},
                                                                            {'role': 'additional_train'}]}
        result = finalizer.combined_metadata(source, base, p)
        self.assertEqual(result['index_sha256'], 'new-index')
        self.assertEqual(result['base_download_metadata']['index_sha256'], 'old-index')
        self.assertEqual(result['games'], source['games'])
        self.assertNotIn('retrieved_utc', result)
        self.assertEqual(source['retrieved_utc'], 'old-time')

    def test_provenance_enrichment_is_idempotent(self):
        base = {'index_sha256': 'old', 'games': []}
        p = {'additional_index_sha256': 'new', 'retrieval_batches': []}
        first = finalizer.combined_metadata(base, base, p)
        self.assertEqual(finalizer.combined_metadata(first, base, p), first)

    def test_finalizer_refuses_active_builder(self):
        with tempfile.TemporaryDirectory(dir=e.ROOT / '.test_tmp') as tmp:
            root = Path(tmp)
            (root / 'expansion.lock').write_text('123')
            with mock.patch.object(e, 'load_plan', return_value={}):
                with self.assertRaisesRegex(ValueError, 'still running'):
                    finalizer.finalize(root)


if __name__ == '__main__':
    unittest.main()
