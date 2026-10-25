"""Download a small, cached, single-session research corpus from Tenhou itself.

Only indexed compressed phoenix logs are fetched. Original records remain local;
this script does not publish or mirror them. Source terms: tenhou.net/sc/raw/.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
BASE = 'https://tenhou.net/'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=ROOT/'tenhou_data')
    p.add_argument('--games', type=int, default=192)
    p.add_argument('--days', type=int, default=6)
    p.add_argument('--delay', type=float, default=1.)
    args = p.parse_args()
    if args.games < 3 or args.days < 3 or args.delay < 1:
        p.error('At least three games/days; download delay must be >=1 second')
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    lock = root/'download.lock'
    with lock.open('x') as handle:
        handle.write(str(datetime.now(timezone.utc)))
    try:
        index = root/'official_index_old.txt'
        if not index.exists():
            content = fetch(BASE+'sc/raw/list.cgi?old')
            index.write_bytes(content)
        entries = re.findall(r"file:'([^']*scc[^']*)',size:(\d+)", index.read_text())
        entries = [(name, int(size)) for name, size in entries if size and name.endswith('.gz')]
        if not entries:
            raise RuntimeError('Official index has no compressed phoenix entries')
        # Spread dates across the cached official archive; no outcome selection.
        positions = [round(i*(len(entries)-1)/(args.days-1)) for i in range(args.days)]
        candidates = []
        for position in positions:
            name, size = entries[position]
            local = root/'indices'/Path(name).name
            local.parent.mkdir(exist_ok=True)
            if not local.exists():
                content = fetch(BASE+'sc/raw/dat/'+name)
                if len(content) != size:
                    raise RuntimeError(f'Index size changed for {name}: {len(content)} != {size}')
                local.write_bytes(content)
                time.sleep(args.delay)
            content = gzip.decompress(local.read_bytes()).decode('utf-8')
            day = []
            for line in content.splitlines():
                text = html.unescape(line)
                found = re.search(r'log=([0-9a-z-]+)', text)
                if not found:
                    continue
                game_id = found[1]
                kind = int(game_id[13:17], 16)
                if kind & 8 and not kind & (16 | 2 | 4):
                    day.append({'id': game_id, 'index': name,
                                'table_label': re.sub('<[^>]*>', '', text)[:130]})
            day.sort(key=lambda row: sha(row['id'].encode()))
            candidates.append(day)
            print(f'index {name}: {len(day)} four-player red kuitan hanchan', flush=True)
        selected = []
        quota = (args.games + args.days - 1)//args.days
        rejected = []
        raw = root/'raw'
        raw.mkdir(exist_ok=True)
        for day in candidates:
            accepted = 0
            for row in day:
                if accepted >= quota or len(selected) >= args.games:
                    break
                path = raw/(row['id']+'.xml')
                try:
                    if not path.exists():
                        data = fetch(BASE+'0/log/?'+row['id'])
                        ET.fromstring(data)
                        path.write_bytes(data)
                        time.sleep(args.delay)
                    data = path.read_bytes()
                    tree = ET.fromstring(data)
                    go, users = tree.find('GO'), tree.find('UN')
                    kind = int(go.attrib['type'])
                    ranks = [int(x) for x in users.attrib['dan'].split(',')]
                    rates = [float(x) for x in users.attrib['rate'].split(',')]
                    if not kind & 8 or kind & (16 | 2 | 4) or len(ranks) != 4 or min(ranks) < 16:
                        raise ValueError(f'Not qualifying phoenix 4p hanchan: {kind}, ranks={ranks}')
                    if not any('owari' in x.attrib for x in tree):
                        raise ValueError('Missing final result')
                    selected.append({**row, 'sha256': sha(data), 'bytes': len(data),
                                     'go_type': kind, 'dan': ranks, 'rate': rates,
                                     'source': BASE+'0/log/?'+row['id']})
                    accepted += 1
                    if len(selected) % 8 == 0:
                        print(f'downloaded {len(selected)}/{args.games}', flush=True)
                except Exception as exc:
                    rejected.append({'id': row['id'], 'error': str(exc)})
                    print(f'rejected {row["id"]}: {exc}', flush=True)
                    # Do not hammer a service if requests are being rejected.
                    if len(rejected) >= 5 and not selected:
                        raise RuntimeError('Repeated download failures; stopping single session') from exc
                    time.sleep(args.delay)
                finally:
                    manifest = {'source': 'https://tenhou.net/sc/raw/',
                                'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                                'index_sha256': sha(index.read_bytes()),
                                'selection': 'phoenix index; 4p hanchan; red/kuitan; all players >=7 dan; no outcome filter',
                                'games': selected, 'rejected': rejected,
                                'usage': 'Local research only. Original source terms apply; do not redistribute logs.'}
                    (root/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
        if len(selected) < args.games:
            raise RuntimeError(f'Only downloaded {len(selected)} of requested {args.games}')
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
