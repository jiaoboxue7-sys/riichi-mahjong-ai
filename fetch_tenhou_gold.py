"""Download a date-disjoint gold holdout from the Tenhou phoenix archive.

Offline-testable: the HTTP layer is a pluggable transport so the unit tests can
exercise filtering, validation, retry, resume and the insufficient-quota failure
without touching the network. No model is loaded and no game is scored here.
"""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import gzip
import hashlib
import heapq
import html
import json
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

BASE = 'https://tenhou.net/'
GAME_ID_RE = re.compile(r'^\d{8}\d{2}gm-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{8}$')
INDEX_ENTRY_RE = re.compile(r"file:'([^']*scc[^']*)',size:(\d+)")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def parse_date(game_id):
    """Validate and return the 8-digit date prefix, or raise on malformed ids."""
    if not isinstance(game_id, str) or not GAME_ID_RE.match(game_id):
        raise ValueError(f'Malformed game id: {game_id!r}')
    date = game_id[:8]
    datetime.strptime(date, '%Y%m%d')  # raises ValueError on impossible dates
    return date


def index_kind_ok(game_id):
    kind = int(game_id[13:17], 16)
    return bool(kind & 8) and not bool(kind & (16 | 2 | 4))


def default_transport(url, timeout):
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


class GoldDownloader:
    def __init__(self, directory, transport=None, delay=1.0, timeout=40, retries=3):
        self.root = Path(directory)
        self.transport = transport or default_transport
        self.delay = delay
        self.timeout = timeout
        self.retries = retries

    def fetch(self, url):
        last = None
        for attempt in range(self.retries + 1):
            try:
                return self.transport(url, self.timeout)
            except Exception as exc:  # noqa: BLE001 - transport errors surface as retries
                last = exc
                if attempt < self.retries:
                    time.sleep(self.delay)
        raise RuntimeError(f'Failed after {self.retries + 1} attempts: {url}') from last

    def load_index(self, refresh=False):
        index = self.root / 'official_index_old.txt'
        if refresh or not index.exists():
            index.parent.mkdir(parents=True, exist_ok=True)
            print('fetching official index (list.cgi?old) ...', flush=True)
            index.write_bytes(self.fetch(BASE + 'sc/raw/list.cgi?old'))
        content = index.read_text()
        entries = [(name, int(size)) for name, size in INDEX_ENTRY_RE.findall(content)
                   if size and name.endswith('.gz')]
        if not entries:
            raise RuntimeError('Official index has no compressed phoenix entries')
        print(f'official index: {len(entries)} entries', flush=True)
        return entries

    def index_games(self, entry):
        """Yield (game_id, index_name) for one compressed per-date index."""
        name, size = entry
        local = self.root / 'indices' / Path(name).name
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            content = self.fetch(BASE + 'sc/raw/dat/' + name)
            if len(content) != size:
                raise RuntimeError(f'Index size changed for {name}: {len(content)} != {size}')
            local.write_bytes(content)
        text = gzip.decompress(local.read_bytes()).decode('utf-8')
        for line in text.splitlines():
            found = re.search(r'log=([0-9a-z-]+)', html.unescape(line))
            if found:
                yield found[1], name


def load_existing_bans(manifests):
    """Collect banned dates, ids and raw content hashes from existing datasets.

    Also verifies internal consistency: every game date appears in date_split
    and every date_split key is an 8-digit date.
    """
    dates, ids, raw = set(), set(), set()
    for directory in manifests:
        manifest = json.loads(Path(directory, 'dataset_manifest.json').read_text('utf-8'))
        split_dates = set(manifest.get('date_split', {}))
        for date in split_dates:
            datetime.strptime(date, '%Y%m%d')
        for game in manifest['games']:
            date = parse_date(game['id'])
            if date not in split_dates:
                raise ValueError(f'Game date {date} not in date_split for {game["id"]}')
            dates.add(date)
            ids.add(game['id'])
            if game.get('raw_sha256'):
                raw.add(game['raw_sha256'])
    return {'dates': dates, 'ids': ids, 'raw_sha256': raw}


def allowed(date, mode, banned_dates, max_date):
    if date in banned_dates:
        return False
    if mode == 'future-only':
        return date > max_date
    if mode == 'new-dates':
        return True
    raise ValueError(f'Unknown mode {mode!r}')


def entry_date(name):
    """Extract and validate the 8-digit date embedded in an index filename."""
    match = re.search(r'(\d{8})', name)
    if not match:
        return None
    try:
        datetime.strptime(match.group(1), '%Y%m%d')
    except ValueError:
        return None
    return match.group(1)


def plan(downloader, entries, mode, banned, max_date, max_scan=0, stream=None):
    """Deterministic ordered candidate list: sorted dates, sha-sorted ids within a date.

    Entries whose filename date is already known to be out of range are skipped
    without downloading their index. ``stream`` is an optional writable for
    progress lines (defaults to stdout).
    """
    import sys as _sys
    out = stream or _sys.stdout
    per_date = {}
    seen_ids = set()
    scanned = 0
    for entry in (entries[:max_scan] if max_scan else entries):
        name = entry[0]
        date = entry_date(name)
        if date is not None and not allowed(date, mode, banned['dates'], max_date):
            continue  # date out of range: no need to download this index
        scanned += 1
        print(f'scan {scanned}: {name} date={date or "?"}', flush=True, file=out)
        for game_id, index_name in downloader.index_games(entry):
            try:
                date = parse_date(game_id)
            except ValueError:
                continue
            if not index_kind_ok(game_id) or not allowed(date, mode, banned['dates'], max_date):
                continue
            if game_id in banned['ids'] or game_id in seen_ids:
                continue
            seen_ids.add(game_id)
            per_date.setdefault(date, []).append((game_id, index_name))
    ordered = []
    for date in sorted(per_date):
        rows = sorted(per_date[date], key=lambda row: sha256(row[0].encode()))
        ordered.extend((game_id, index_name, date) for game_id, index_name in rows)
    print(f'plan: {len(ordered)} candidate games across {len(per_date)} dates '
          f'(scanned {scanned} index entries)', flush=True, file=out)
    return ordered


def balanced_candidates(candidates, accepted_per_date):
    """Yield from the least represented non-exhausted date, deterministically.

    The caller updates accepted_per_date after each successful acceptance. Failed
    downloads therefore do not consume a date's allocation. Resume counts may be
    uneven: unrepresented dates are tried before adding to an existing date.
    """
    queues = {}
    for row in candidates:
        queues.setdefault(row[2], deque()).append(row)
    heap = [(accepted_per_date[date], date) for date in queues]
    heapq.heapify(heap)
    while heap:
        _, date = heapq.heappop(heap)
        yield queues[date].popleft()
        if queues[date]:
            heapq.heappush(heap, (accepted_per_date[date], date))


def load_resume(root, mode, banned, max_date):
    """Validate existing accepted records without replacing or deleting raw files."""
    manifest = root / 'manifest.json'
    if not manifest.exists():
        return [], []
    source = json.loads(manifest.read_text(encoding='utf-8'))
    if source.get('mode') != mode:
        raise ValueError('Existing gold mode differs; use a separate directory, never switch implicitly')
    selected, seen = [], set()
    for record in source['games']:
        game_id = record['id']
        date = parse_date(game_id)
        if game_id in seen or game_id in banned['ids'] or not allowed(date, mode, banned['dates'], max_date):
            raise ValueError(f'Existing gold record violates isolation or uniqueness: {game_id}')
        data = (root / 'raw' / (game_id + '.xml')).read_bytes()
        if sha256(data) != record['sha256'] or record['sha256'] in banned['raw_sha256'] or not qualify(data):
            raise ValueError(f'Existing gold raw file failed validation; left unchanged: {game_id}')
        if record.get('date', date) != date:
            raise ValueError(f'Existing gold record has an inconsistent date: {game_id}')
        selected.append({**record, 'date': date})
        seen.add(game_id)
    return selected, list(source.get('rejected', []))


def qualify(raw_bytes):
    """Reuse the phoenix 4p red/kuitan, all >=7-dan, owari-present source rule."""
    tree = ET.fromstring(raw_bytes)
    go, users = tree.find('GO'), tree.find('UN')
    kind = int(go.attrib['type'])
    ranks = [int(x) for x in users.attrib['dan'].split(',')]
    if not kind & 8 or kind & (16 | 2 | 4) or len(ranks) != 4 or min(ranks) < 16:
        return False
    return any('owari' in x.attrib for x in tree)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('tenhou_data_gold'))
    p.add_argument('--existing', type=Path, action='append', default=None,
                   help='dataset directory whose dates/ids are excluded; repeat for more')
    p.add_argument('--mode', choices=['future-only', 'new-dates'], default='future-only',
                   help='future-only: strictly later than the newest existing date; '
                        'new-dates: any date not present in existing manifests')
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--min-dates', type=int, default=5)
    p.add_argument('--delay', type=float, default=1.0)
    p.add_argument('--retries', type=int, default=3)
    p.add_argument('--timeout', type=int, default=40)
    p.add_argument('--max-scan', type=int, default=0, help='limit index entries scanned (testing)')
    p.add_argument('--refresh-index', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='print the plan; download nothing')
    args = p.parse_args()
    if args.games < 3 or args.min_dates < 1 or args.delay < 0 or args.retries < 0 or args.timeout < 1:
        p.error('games>=3, min-dates>=1, delay>=0, retries>=0, timeout>=1')
    args.directory.mkdir(parents=True, exist_ok=True)

    existing = args.existing or [Path('tenhou_data_v2')]
    banned = load_existing_bans(existing)
    max_date = max(banned['dates']) if banned['dates'] else '00000000'
    downloader = GoldDownloader(args.directory, delay=args.delay, timeout=args.timeout, retries=args.retries)
    entries = downloader.load_index(refresh=args.refresh_index)
    candidates = plan(downloader, entries, args.mode, banned, max_date, args.max_scan)

    selected, rejected = load_resume(args.directory, args.mode, banned, max_date)
    selected_ids = {g['id'] for g in selected}
    remaining = [row for row in candidates if row[0] not in selected_ids]
    accepted_per_date = Counter(g['date'] for g in selected)
    dates = sorted(set(accepted_per_date) | {row[2] for row in remaining})
    available_games = len(selected) + len(remaining)
    summary = {'mode': args.mode, 'existing_manifests': [str(x) for x in existing],
               'banned_dates': len(banned['dates']), 'banned_ids': len(banned['ids']),
               'max_existing_date': max_date, 'candidates': len(candidates),
               'target_games': args.games, 'min_dates': args.min_dates,
               'resumed_games': len(selected), 'candidate_dates': dates,
               'per_date': dict(sorted((Counter(row[2] for row in remaining) + accepted_per_date).items())),
               'games_shortfall': max(0, args.games - available_games),
               'dates_shortfall': max(0, args.min_dates - len(dates)),
               'min_dates_satisfiable': len(dates) >= args.min_dates,
               'candidate_quota_satisfiable': available_games >= args.games and len(dates) >= args.min_dates}
    if args.dry_run or not summary['candidate_quota_satisfiable']:
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        if not summary['candidate_quota_satisfiable']:
            print('Insufficient candidate coverage; no game download or manifest update. '
                  'Isolation mode and minimum requirements remain unchanged.', flush=True)
            raise SystemExit(2)
        return

    raw_dir = args.directory / 'raw'
    raw_dir.mkdir(exist_ok=True)
    selection = (f'gold {args.mode} holdout; phoenix index 4p hanchan; red/kuitan; '
                 f'all players >=7 dan; date/ids disjoint from {[str(x) for x in existing]}; '
                 'least-accepted-date first, sha-sorted candidates within each date')
    lock = args.directory / 'download.lock'
    with lock.open('x'):
        lock.write_text(str(datetime.now(timezone.utc)))
    try:
        for game_id, index_name, date in balanced_candidates(remaining, accepted_per_date):
            if len(selected) >= args.games and len(accepted_per_date) >= args.min_dates:
                break
            path = raw_dir / (game_id + '.xml')
            try:
                raw_bytes = path.read_bytes() if path.exists() else None
                if raw_bytes is None:
                    raw_bytes = downloader.fetch(BASE + '0/log/?' + game_id)
                    time.sleep(args.delay)
                if not qualify(raw_bytes):
                    raise ValueError('Not qualifying phoenix 4p hanchan; existing files left unchanged')
                content_hash = sha256(raw_bytes)
                if content_hash in banned['raw_sha256']:
                    raise ValueError('Duplicate raw content hash across datasets')
                if not path.exists():
                    with path.open('xb') as raw_stream:
                        raw_stream.write(raw_bytes)
                selected.append({'id': game_id, 'index': index_name, 'sha256': content_hash,
                                 'bytes': len(raw_bytes), 'source': BASE + '0/log/?' + game_id,
                                 'date': date})
                accepted_per_date[date] += 1
                print(f'ok {game_id} date={date} (selected {len(selected)}/{args.games})', flush=True)
            except Exception as exc:  # noqa: BLE001 - record and continue to next candidate
                rejected.append({'id': game_id, 'error': str(exc)})
                print(f'rejected {game_id}: {exc}', flush=True)
            finally:
                (args.directory / 'manifest.json').write_text(
                    json.dumps({'source': 'https://tenhou.net/sc/raw/',
                                'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                                'mode': args.mode, 'selection': selection,
                                'target_games': args.games, 'min_dates': args.min_dates,
                                'accepted_per_date': dict(sorted(accepted_per_date.items())),
                                'quota_met': len(selected) >= args.games and len(accepted_per_date) >= args.min_dates,
                                'games': selected, 'rejected': rejected,
                                'usage': 'Local research only; do not redistribute logs.'},
                               indent=2, ensure_ascii=False), encoding='utf-8')
    finally:
        lock.unlink()
    if len(selected) < args.games or len(accepted_per_date) < args.min_dates:
        print(json.dumps({**summary, 'selected': len(selected), 'dates': len(accepted_per_date),
                          'accepted_per_date': dict(sorted(accepted_per_date.items())),
                          'accepted_games_shortfall': max(0, args.games - len(selected)),
                          'accepted_dates_shortfall': max(0, args.min_dates - len(accepted_per_date)),
                          'rejected': len(rejected)}, indent=2, ensure_ascii=False), flush=True)
        raise SystemExit(2)  # explicit non-zero: do not loosen isolation silently
    print(json.dumps({**summary, 'selected': len(selected), 'dates': len(accepted_per_date),
                      'accepted_per_date': dict(sorted(accepted_per_date.items())),
                      'rejected': len(rejected)}, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
