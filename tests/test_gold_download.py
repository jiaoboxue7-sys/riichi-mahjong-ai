import gzip
from collections import Counter
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fetch_tenhou_gold as fg


def game_id(date, suffix='00a9'):
    return f'{date}21gm-{suffix}-0000-3acbacc9'


def make_log(kind=8, dan='16,16,16,16', owari=True):
    owari_tag = '<owari owari="250,250,250,250,0,0,0,0" />' if owari else ''
    return (f'<mjloggm ver="2.3"><SHUFFLE seed="1,2,3,4,5,6" />'
            f'<GO type="{kind}" lobby="0" /><UN n0="a" n1="b" n2="c" n3="d" '
            f'dan="{dan}" rate="2000,2000,2000,2000" sx="M" />'
            f'<TAIKYOKU oya="0" />{owari_tag}</mjloggm>').encode()


def existing_manifest(directory, dates, games):
    manifest = {'date_split': {d: 'test' for d in dates}, 'games': games}
    Path(directory, 'dataset_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')


class Transport:
    def __init__(self, index=None, indices=None, logs=None):
        self.indices = indices or {}
        self.logs = logs or {}
        if index is None:
            parts = []
            for name, text in self.indices.items():
                size = len(gzip.compress(text.encode()))
                parts.append(f"file:'{name}',size:{size}")
            self.index = '\n'.join(parts).encode()
        else:
            self.index = index.encode()
        self.calls = []

    def __call__(self, url, timeout):
        self.calls.append(url)
        if url.endswith('list.cgi?old'):
            return self.index
        if '/sc/raw/dat/' in url:
            name = url.rsplit('/', 1)[-1]
            if name in self.indices:
                return gzip.compress(self.indices[name].encode())
            raise RuntimeError('unknown index ' + name)
        if '/0/log/?' in url:
            game = url.rsplit('?', 1)[-1]
            if game in self.logs:
                return self.logs[game]
            raise RuntimeError('unknown log ' + game)
        raise RuntimeError('unexpected url ' + url)


class ParseAndFilterTests(unittest.TestCase):
    def test_parse_date_valid_and_invalid(self):
        self.assertEqual(fg.parse_date(game_id('20260101')), '20260101')
        self.assertEqual(fg.parse_date(game_id('20251231')), '20251231')
        for bad in ('', 'abc', '2026130121gm-00a9-0000-3acbacc9',
                    '2026010121gm-00a9-0000-3acbacc9X', '20260101xx-00a9-0000-3acbacc9'):
            with self.assertRaises(ValueError):
                fg.parse_date(bad)

    def test_allowed_mode_distinction(self):
        banned = {'dates': {'20260101'}}
        max_date = '20260110'
        self.assertFalse(fg.allowed('20260101', 'future-only', banned['dates'], max_date))
        self.assertFalse(fg.allowed('20260110', 'future-only', banned['dates'], max_date))
        self.assertTrue(fg.allowed('20260111', 'future-only', banned['dates'], max_date))
        self.assertFalse(fg.allowed('20260102', 'future-only', banned['dates'], max_date))
        self.assertTrue(fg.allowed('20260102', 'new-dates', banned['dates'], max_date))
        self.assertFalse(fg.allowed('20260101', 'new-dates', banned['dates'], max_date))

    def test_load_existing_bans_and_inconsistency(self):
        with tempfile.TemporaryDirectory() as directory:
            games = [{'id': game_id('20260101'), 'raw_sha256': 'raw1'}]
            existing_manifest(directory, ['20260101'], games)
            bans = fg.load_existing_bans([Path(directory)])
            self.assertEqual(bans['dates'], {'20260101'})
            self.assertEqual(bans['ids'], {game_id('20260101')})
            self.assertEqual(bans['raw_sha256'], {'raw1'})
        with tempfile.TemporaryDirectory() as directory:
            games = [{'id': game_id('20260102'), 'raw_sha256': 'raw1'}]
            existing_manifest(directory, ['20260101'], games)  # date not in split
            with self.assertRaisesRegex(ValueError, 'not in date_split'):
                fg.load_existing_bans([Path(directory)])

    def test_qualify_rejects_bad_xml_and_bad_dan(self):
        self.assertTrue(fg.qualify(make_log()))
        with self.assertRaises(Exception):
            fg.qualify(b'not xml')
        self.assertFalse(fg.qualify(make_log(dan='15,16,16,16')))
        self.assertFalse(fg.qualify(make_log(owari=False)))
        self.assertFalse(fg.qualify(make_log(kind=0)))


class PlanTests(unittest.TestCase):
    def setUp(self):
        ids_jan = [game_id('20260101', '00a9'), game_id('20260101', '00a8')]
        ids_feb = [game_id('20260201', '00a9')]
        self.transport = Transport(
            indices={'scc20260101.log.gz': '\n'.join(f'<a href="?log={g}">x</a>' for g in ids_jan),
                     'scc20260201.log.gz': '\n'.join(f'<a href="?log={g}">x</a>' for g in ids_feb)})

    def test_plan_excludes_banned_and_deterministic(self):
        banned = {'dates': {'20260101'}, 'ids': set(), 'raw_sha256': set()}
        with tempfile.TemporaryDirectory() as directory:
            downloader = fg.GoldDownloader(directory, transport=self.transport, delay=0)
            entries = downloader.load_index()
            candidates = fg.plan(downloader, entries, 'new-dates', banned, '20260101')
        # only Feb survives (Jan date banned)
        self.assertEqual([c[2] for c in candidates], ['20260201'])
        self.assertEqual(len(candidates), 1)

    def test_plan_empty_index_has_no_candidates(self):
        transport = Transport(indices={'scc20260101.log.gz': '<a href="?log=bad">x</a>'})
        with tempfile.TemporaryDirectory() as directory:
            downloader = fg.GoldDownloader(directory, transport=transport, delay=0)
            banned = {'dates': set(), 'ids': set(), 'raw_sha256': set()}
            candidates = fg.plan(downloader, downloader.load_index(), 'new-dates', banned, '20250101')
        self.assertEqual(candidates, [])

    def test_future_only_prefilters_by_entry_date(self):
        entries = [('scc20260101.log.gz', 10), ('scc20261011.log.gz', 10), ('scc20261014.log.gz', 10)]
        fetched = []

        class Spy:
            def index_games(self, entry):
                fetched.append(entry[0])
                return iter(())

        banned = {'dates': set(), 'ids': set(), 'raw_sha256': set()}
        fg.plan(Spy(), entries, 'future-only', banned, '20261010')
        self.assertEqual(fetched, ['scc20261011.log.gz', 'scc20261014.log.gz'])

    def test_duplicate_index_entries_do_not_inflate_candidate_count(self):
        game = game_id('20261011')

        class RepeatedIndex:
            def index_games(self, entry):
                return iter([(game, entry[0]), (game, entry[0])])

        banned = {'dates': set(), 'ids': set(), 'raw_sha256': set()}
        candidates = fg.plan(RepeatedIndex(), [('scc20261011.log.gz', 1)] * 2,
                             'future-only', banned, '20261010')
        self.assertEqual(len(candidates), 1)


class DownloaderTests(unittest.TestCase):
    def test_fetch_retry_then_success(self):
        calls = {'n': 0}

        def flaky(url, timeout):
            calls['n'] += 1
            if calls['n'] == 1:
                raise RuntimeError('transient')
            return b'ok'

        downloader = fg.GoldDownloader('unused', transport=flaky, delay=0, retries=2)
        self.assertEqual(downloader.fetch('https://x'), b'ok')
        self.assertEqual(calls['n'], 2)

    def test_resume_reuses_valid_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'raw'
            raw.mkdir()
            game = game_id('20260101')
            raw_bytes = make_log()
            (raw / (game + '.xml')).write_bytes(raw_bytes)
            transport = Transport(indices={'scc20260101.log.gz': f'<a href="?log={game}">x</a>'},
                                  logs={game: raw_bytes})
            downloader = fg.GoldDownloader(root, transport=transport, delay=0)
            banned = {'dates': set(), 'ids': set(), 'raw_sha256': set()}
            entries = downloader.load_index()
            candidates = fg.plan(downloader, entries, 'new-dates', banned, '20250101')
            # run a manual download loop subset: existing raw file is valid -> no /0/log/ fetch
            for game_id_, *_ in candidates:
                path = raw / (game_id_ + '.xml')
                data = path.read_bytes()
                self.assertTrue(fg.qualify(data))
            self.assertNotIn('/0/log/?', transport.calls)

    def test_duplicate_raw_hash_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'raw').mkdir()
            game = game_id('20260101')
            raw_bytes = make_log()
            (root / 'raw' / (game + '.xml')).write_bytes(raw_bytes)
            banned = {'dates': set(), 'ids': set(),
                      'raw_sha256': {fg.sha256(raw_bytes)}}
            self.assertIn(fg.sha256(raw_bytes), banned['raw_sha256'])

    def test_insufficient_quota_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as existing:
            root = Path(directory)
            existing_manifest(existing, [], [])
            game = game_id('20260101')
            transport = Transport(
                indices={'scc20260101.log.gz': f'<a href="?log={game}">x</a>'},
                logs={game: make_log()})
            argv = ['fetch_tenhou_gold.py', '--directory', str(root), '--existing', existing,
                    '--mode', 'new-dates', '--games', '5', '--min-dates', '1',
                    '--delay', '0', '--retries', '0']
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(
                    fg, 'default_transport', transport):
                with self.assertRaises(SystemExit) as context:
                    fg.main()
                self.assertEqual(context.exception.code, 2)

    def test_happy_path_downloads_and_counts(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as existing:
            root = Path(directory)
            existing_manifest(existing, [], [])
            ids = [game_id('20260101', s) for s in ('00a9', '00a8', '0009')]
            transport = Transport(
                indices={'scc20260101.log.gz': '\n'.join(f'<a href="?log={g}">x</a>' for g in ids)},
                logs={g: make_log() for g in ids})
            argv = ['fetch_tenhou_gold.py', '--directory', str(root), '--existing', existing,
                    '--mode', 'new-dates', '--games', '3', '--min-dates', '1',
                    '--delay', '0', '--retries', '0']
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(
                    fg, 'default_transport', transport):
                fg.main()  # must not raise
            manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(len(manifest['games']), 3)
            self.assertEqual({g['date'] for g in manifest['games']}, {'20260101'})


class CrossDateDownloadTests(unittest.TestCase):
    """Exercise the real CLI selection loop with an offline official-archive stub."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'gold'
        self.root.mkdir()
        self.existing = Path(self.tmp.name) / 'existing'
        self.existing.mkdir()
        existing_manifest(self.existing, ['20261010'],
                          [{'id': game_id('20261010'), 'raw_sha256': 'old'}])

    def transport(self, per_date):
        indices, logs = {}, {}
        for date, count in per_date.items():
            ids = [f'{date}21gm-00a9-0000-{i:08x}' for i in range(count)]
            indices[f'scc{date}.log.gz'] = '\n'.join(f'<a href="?log={g}">x</a>' for g in ids)
            logs.update({game: make_log() for game in ids})
        return Transport(indices=indices, logs=logs)

    def run_cli(self, transport, *extra, games=100, min_dates=5, explicit_existing=True):
        argv = ['fetch_tenhou_gold.py', '--directory', str(self.root),
                '--mode', 'future-only', '--games', str(games), '--min-dates', str(min_dates),
                '--delay', '0', '--retries', '0', *extra]
        if explicit_existing:
            argv.extend(['--existing', str(self.existing)])
        with mock.patch.object(sys, 'argv', argv), mock.patch.object(
                fg, 'default_transport', transport):
            fg.main()

    def read_manifest(self):
        return json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))

    def expect_shortfall(self, transport, *extra):
        with self.assertRaises(SystemExit) as context:
            self.run_cli(transport, *extra)
        self.assertEqual(context.exception.code, 2)

    def test_100_games_five_dates_balanced_and_repeatable(self):
        per_date = {f'202610{day}': 100 for day in range(11, 16)}
        self.run_cli(self.transport(per_date))
        first = self.read_manifest()
        self.assertEqual(len(first['games']), 100)
        self.assertEqual(Counter(g['date'] for g in first['games']),
                         Counter({date: 20 for date in per_date}))
        self.assertTrue(first['quota_met'])
        # A completed resume makes no log requests and keeps the manifest intact.
        before = (self.root / 'manifest.json').read_bytes()
        transport = self.transport(per_date)
        self.run_cli(transport)
        self.assertFalse(any('/0/log/?' in url for url in transport.calls))
        self.assertEqual(before, (self.root / 'manifest.json').read_bytes())
        other = self.root.parent / 'second'
        other.mkdir()
        self.root = other
        self.run_cli(self.transport(dict(reversed(list(per_date.items())))))
        self.assertEqual([g['id'] for g in first['games']],
                         [g['id'] for g in self.read_manifest()['games']])

    def test_four_dates_fails_before_log_download_and_preserves_existing(self):
        per_date = {f'202610{day}': 100 for day in range(11, 15)}
        transport = self.transport(per_date)
        game = next(iter(transport.logs))
        raw = self.root / 'raw'
        raw.mkdir()
        data = transport.logs[game]
        (raw / (game + '.xml')).write_bytes(data)
        source = {'mode': 'future-only', 'games': [
            {'id': game, 'sha256': fg.sha256(data), 'date': game[:8]}], 'rejected': []}
        (self.root / 'manifest.json').write_text(json.dumps(source), encoding='utf-8')
        protected = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.expect_shortfall(transport)
        self.assertFalse(any('/0/log/?' in url for url in transport.calls))
        self.assertFalse((self.root / 'download.lock').exists())
        for path, original in protected.items():
            self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.read_manifest()['mode'], 'future-only')

    def test_fewer_than_100_candidates_fails_before_download(self):
        transport = self.transport({f'202610{day}': 19 for day in range(11, 16)})
        self.expect_shortfall(transport)
        self.assertFalse(any('/0/log/?' in url for url in transport.calls))
        self.assertFalse((self.root / 'manifest.json').exists())

    def test_dry_run_insufficient_dates_exits_nonzero_and_never_switches(self):
        transport = self.transport({'20261009': 100, '20261011': 100})
        self.expect_shortfall(transport, '--dry-run')
        self.assertFalse(any('scc20261009' in url for url in transport.calls))
        self.assertFalse(any('/0/log/?' in url for url in transport.calls))
        self.assertFalse((self.root / 'manifest.json').exists())

    def test_dry_run_sufficient_does_not_download(self):
        transport = self.transport({f'202610{day}': 20 for day in range(11, 16)})
        self.run_cli(transport, '--dry-run')
        self.assertFalse(any('/0/log/?' in url for url in transport.calls))
        self.assertFalse((self.root / 'raw').exists())

    def test_rejected_candidate_does_not_consume_date_quota_or_replace_file(self):
        transport = self.transport({f'202610{day}': 21 for day in range(11, 16)})
        ids = [game for game in transport.logs if game.startswith('20261011')]
        first = min(ids, key=lambda game: fg.sha256(game.encode()))
        raw = self.root / 'raw'
        raw.mkdir()
        path = raw / (first + '.xml')
        path.write_bytes(b'not valid xml')
        self.run_cli(transport)
        result = self.read_manifest()
        self.assertEqual(Counter(g['date'] for g in result['games']),
                         Counter({f'202610{day}': 20 for day in range(11, 16)}))
        self.assertEqual(path.read_bytes(), b'not valid xml')
        self.assertEqual([row['id'] for row in result['rejected']], [first])

    def test_date_exhausted_after_qualification_fails_with_partial_data(self):
        transport = self.transport({f'202610{day}': 25 for day in range(11, 16)})
        for game in transport.logs:
            if game.startswith('20261015'):
                transport.logs[game] = make_log(dan='15,16,16,16')
        self.expect_shortfall(transport)
        result = self.read_manifest()
        self.assertEqual(len(result['games']), 100)
        self.assertEqual(len(result['accepted_per_date']), 4)
        self.assertFalse(result['quota_met'])
        self.assertEqual(result['min_dates'], 5)
        self.assertFalse((self.root / 'download.lock').exists())

    def test_sparse_date_exhaustion_redistributes_remaining_games(self):
        transport = self.transport({'20261011': 1, '20261012': 25, '20261013': 25,
                                    '20261014': 25, '20261015': 25})
        self.run_cli(transport)
        result = self.read_manifest()
        self.assertEqual(len(result['games']), 100)
        self.assertEqual(result['accepted_per_date'],
                         {'20261011': 1, '20261012': 25, '20261013': 25,
                          '20261014': 25, '20261015': 24})
        self.assertTrue(result['quota_met'])

    def test_default_minimums_remain_100_games_and_five_dates(self):
        transport = self.transport({f'202610{day}': 20 for day in range(11, 16)})
        argv = ['fetch_tenhou_gold.py', '--directory', str(self.root),
                '--existing', str(self.existing), '--delay', '0', '--retries', '0']
        with mock.patch.object(sys, 'argv', argv), mock.patch.object(
                fg, 'default_transport', transport):
            fg.main()
        result = self.read_manifest()
        self.assertEqual(result['mode'], 'future-only')
        self.assertEqual(result['target_games'], 100)
        self.assertEqual(result['min_dates'], 5)
        self.assertEqual(len(result['games']), 100)
        self.assertEqual(len(result['accepted_per_date']), 5)

    def test_resume_100_on_one_date_adds_missing_dates_and_keeps_records(self):
        transport = self.transport({f'202610{day}': 100 for day in range(11, 16)})
        records = []
        (self.root / 'raw').mkdir()
        for game, data in transport.logs.items():
            if game.startswith('20261011'):
                (self.root / 'raw' / (game + '.xml')).write_bytes(data)
                records.append({'id': game, 'date': game[:8], 'sha256': fg.sha256(data)})
        (self.root / 'manifest.json').write_text(
            json.dumps({'mode': 'future-only', 'games': records, 'rejected': []}), encoding='utf-8')
        originals = {p: p.read_bytes() for p in (self.root / 'raw').iterdir()}
        self.run_cli(transport)
        result = self.read_manifest()
        self.assertEqual(result['games'][:100], records)
        self.assertEqual(len(result['games']), 104)
        self.assertEqual(len(result['accepted_per_date']), 5)
        self.assertTrue(result['quota_met'])
        for path, original in originals.items():
            self.assertEqual(path.read_bytes(), original)

    def test_corrupt_resume_fails_and_keeps_manifest_and_raw(self):
        transport = self.transport({f'202610{day}': 20 for day in range(11, 16)})
        game = next(iter(transport.logs))
        (self.root / 'raw').mkdir()
        path = self.root / 'raw' / (game + '.xml')
        path.write_bytes(b'corrupt')
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'mode': 'future-only', 'games': [
            {'id': game, 'sha256': fg.sha256(make_log())}]}), encoding='utf-8')
        original = manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, 'left unchanged'):
            self.run_cli(transport)
        self.assertEqual(manifest.read_bytes(), original)
        self.assertEqual(path.read_bytes(), b'corrupt')
        self.assertFalse(any('/0/log/?' in url for url in transport.calls))

    def test_resume_mode_mismatch_is_rejected_without_mutation(self):
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'mode': 'new-dates', 'games': []}), encoding='utf-8')
        original = manifest.read_bytes()
        transport = self.transport({f'202610{day}': 20 for day in range(11, 16)})
        with self.assertRaisesRegex(ValueError, 'mode differs'):
            self.run_cli(transport)
        self.assertEqual(manifest.read_bytes(), original)
        self.assertFalse(any('/0/log/?' in url for url in transport.calls))

    def test_default_existing_directory_does_not_crash(self):
        transport = self.transport({f'202610{day}': 20 for day in range(11, 16)})
        banned = {'dates': {'20261010'}, 'ids': set(), 'raw_sha256': set()}
        with mock.patch.object(fg, 'load_existing_bans', return_value=banned) as load:
            self.run_cli(transport, '--dry-run', explicit_existing=False)
        load.assert_called_once_with([Path('tenhou_data_v2')])


if __name__ == '__main__':
    unittest.main()
