"""Build/audit public sidecars for existing train/validation logs; never train.

Existing raw files and shards stay read-only. Referee wall length is used ONLY
as an independent assertion, never as a feature input. No test/gold is opened.
"""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np

from v6_public_context import SCHEMA, RAW_NAMES, public_values, global_extra, require

ROOT = Path(__file__).resolve().parent
ORIGINAL_SHA = '7742b579c83b0599e108901189d8682e27900cfc065e317e01ae0fa33569b582'
EXPANDED_SHA = '5f51388656d0a5b252e6dec323d7e3256996f07bdf39a536a9a1a44846d2a446'
SOURCE_FILES = ('v6_public_context.py', 'build_v6_public_context.py', 'env_adapter.py',
                'full_policy.py', 'tenhou_replay.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def load_corpus(data):
    path = Path(data) / 'dataset_manifest.json'
    digest = sha(path)
    require(digest in (ORIGINAL_SHA, EXPANDED_SHA), 'Unsupported dataset manifest SHA256')
    manifest = json.loads(path.read_text('utf-8'))
    records = [r for r in manifest['games'] if r['split'] in ('train', 'validation')]
    expected = (5000, 3089422) if digest == EXPANDED_SHA else (1890, 1174080)
    for split, counts in [('train', expected), ('validation', (63, 39716))]:
        selected = [r for r in records if r['split'] == split]
        require((len(selected), sum(r['samples'] for r in selected)) == counts, 'Frozen split counts changed')
    require(len({r['id'] for r in records}) == len(records), 'Duplicate corpus IDs')
    for r in records:
        require(Path(r['id']).name == r['id'] and '/' not in r['id'] and '\\' not in r['id'], 'Unsafe game ID')
    if digest == EXPANDED_SHA:
        original_path = ROOT / 'tenhou_data_v2/dataset_manifest.json'
        require(sha(original_path) == ORIGINAL_SHA, 'Original reference manifest changed')
        original = json.loads(original_path.read_text('utf-8'))
        require([r for r in manifest['games'] if r['split'] == 'validation'] ==
                [r for r in original['games'] if r['split'] == 'validation'],
                'Expanded validation differs from original 63-game validation')
    return digest, records


def signature(tiles, state, actions, label, kind):
    h = hashlib.sha256(np.asarray([len(actions), label, kind], dtype='<i8').tobytes())
    for a in (tiles, state, actions):
        h.update(np.asarray(a, dtype='<f2', order='C').tobytes())
    return h.digest()


def worker_init():
    import torch
    torch.set_num_threads(1)


def build_game(job):
    data, record, out = job
    data, out = Path(data), Path(out)
    from full_policy import KINDS
    from tenhou_pipeline import validate_shard
    from tenhou_replay import replay_game, split_rounds, ints
    raw_path = data / 'raw' / (record['id'] + '.xml')
    source_path = data / 'shards' / (record['id'] + '.npz')
    require(sha(raw_path) == record['raw_sha256'], 'Raw checksum mismatch')
    require(sha(source_path) == record['shard_sha256'], 'Source shard checksum mismatch')
    with np.load(source_path, allow_pickle=False) as archive:
        source = {k: archive[k] for k in ('tiles','global_state','actions','offsets','labels','kinds')}
    validate_shard(source)
    n = len(source['labels'])
    require(n == record['samples'], 'Manifest sample count mismatch')
    identities = defaultdict(deque)
    row_sha = np.empty(n, dtype='S32')
    for i in range(n):
        lo, hi = source['offsets'][i:i+2]
        key = signature(source['tiles'][i], source['global_state'][i], source['actions'][lo:hi],
                        source['labels'][i], source['kinds'][i])
        identities[key].append(i)
        row_sha[i] = key
    initial = []
    for events in split_rounds(raw_path.read_bytes()):
        a = events[0].attrib
        seed = ints(a['seed'])
        initial.append(dict(kyoku=seed[0] % 4 + 1, wind=seed[0] // 4, oya=int(a['oya'])))
    visible = np.zeros((n, 34), dtype=np.uint8)
    values = np.zeros((n, 11), dtype=np.uint8)
    order = np.full(n, -1, dtype=np.int32)
    by_signature = {}
    last_env, round_index, observed = None, -1, 0
    live_hist = np.zeros(71, dtype=np.int64)
    kan_rows = 0

    def observe(environment, view, encoded, label, kind):
        nonlocal last_env, round_index, observed, kan_rows
        if environment is not last_env:
            last_env = environment
            round_index += 1
        require(round_index < len(initial), 'Too many replay rounds')
        expected = initial[round_index]
        require(view.kyoku_number == expected['kyoku'] and view.round_wind == expected['wind']
                and view.oya == expected['oya'], f'{record["id"]}: XML/public kyoku mismatch')
        key = signature(encoded.tiles, encoded.global_state, encoded.actions, label, KINDS.index(kind))
        require(key in identities and identities[key], f'{record["id"]}: unmatched exact decision identity')
        i = identities[key].popleft()
        v, context = public_values(view)
        # Referee scalar is an assertion only, never used to compute context.
        actual_live = len(environment.wall) - 14
        require(int(context[1]) == actual_live,
                f'{record["id"]} row {i}: public live-wall {int(context[1])} != referee {actual_live}; '
                f'kinds={[c.kind for c in view.candidates]}, last_events={view.public_events[-2:]}')
        marker = (v.tobytes(), context.tobytes())
        require(key not in by_signature or by_signature[key] == marker,
                'Identical legacy rows have ambiguous new public features')
        by_signature[key] = marker
        visible[i], values[i], order[i] = v, context, observed
        observed += 1
        live_hist[int(context[1])] += 1
        kan_rows += any(len(m) == 4 for ms in view.melds for m in ms)

    samples, labels, kinds, audit = replay_game(raw_path, sample_observer=observe)
    require(observed == n == len(samples) and not any(identities.values()) and (order >= 0).all(),
            'Incomplete replay identity coverage')
    require(audit == record['round_audit'] and round_index + 1 == len(initial), 'Round audit changed')
    global_extra(values)
    require(sha(raw_path) == record['raw_sha256'] and sha(source_path) == record['shard_sha256'],
            'Original data changed during build')
    payload = dict(visible=visible, public_raw=values, row_sha=row_sha, replay_order=order,
                   labels=source['labels'], kinds=source['kinds'],
                   source_shard_sha=np.array(record['shard_sha256']), schema=np.array(SCHEMA))
    temporary = out.with_suffix('.npz.tmp')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream, **payload)
    temporary.replace(out)
    return dict(id=record['id'], split=record['split'], samples=n, sidecar=out.name,
                sha256=sha(out), source_raw_sha256=record['raw_sha256'],
                source_shard_sha256=record['shard_sha256'],
                source_verified=True, kyoku_xml_verified=True, live_wall_referee_verified=True,
                decisions_after_kan=kan_rows, rounds=len(initial),
                reordered_decisions=int(np.count_nonzero(order != np.arange(n))),
                live_wall_histogram=live_hist.tolist(), kyoku_histogram=np.bincount(values[:,0],minlength=5)[1:].tolist())


def verify(data, output):
    data, output = Path(data), Path(output)
    digest, records = load_corpus(data)
    m = json.loads((output / 'manifest.json').read_text('utf-8'))
    require(m['schema'] == SCHEMA and m['completed'] is True and m['dataset_manifest_sha256'] == digest,
            'Incomplete or incompatible public manifest')
    require(m['source_files_sha256'] == {f: sha(ROOT/f) for f in SOURCE_FILES}, 'Builder/feature sources changed')
    require([r['id'] for r in m['games']] == [r['id'] for r in records], 'Public record order/coverage mismatch')
    count = 0
    for r, info in zip(records, m['games']):
        require(info['source_shard_sha256'] == r['shard_sha256'] and info['source_raw_sha256'] == r['raw_sha256'],
                'Context/source identity mismatch')
        path = output / 'sidecars' / (r['id'] + '.npz')
        require(sha(path) == info['sha256'], 'Sidecar checksum mismatch')
        with np.load(path, allow_pickle=False) as z:
            require(z['visible'].shape == (r['samples'],34) and (z['visible'] <= 4).all(), 'Invalid visible array')
            require(z['public_raw'].shape == (r['samples'],11), 'Invalid context array')
            global_extra(z['public_raw'])
            require(str(z['schema']) == SCHEMA and str(z['source_shard_sha']) == r['shard_sha256'], 'Wrong sidecar schema/source')
            require(z['row_sha'].shape == (r['samples'],), 'Invalid row identities')
        count += r['samples']
    result = dict(passed=True, completed=True, games=len(records), decisions=count,
                  dataset_manifest_sha256=digest, context_manifest_sha256=sha(output/'manifest.json'),
                  kyoku_source='public Observation.kyoku_index + 1, checked against every replayed XML INIT',
                  live_wall_source='70 - (total river length + quad count - open meld count + own extra tile)',
                  all_retained_decisions_checked_against_referee=True, training_started=False,
                  features_never_receive_environment=True, test_or_gold_opened=False)
    write_json(output / 'verification.json', result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'tenhou_data_5000')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(argv)
    require(1 <= args.workers <= min(16, os.cpu_count() or 1), 'Invalid worker count')
    data, output = args.data.resolve(), args.output.resolve()
    require((ROOT/'v6_20261030').resolve() in output.parents, 'Output must be under v6_20261030')
    if args.verify_only:
        print(json.dumps(verify(data,output),ensure_ascii=False,indent=2)); return
    digest, records = load_corpus(data)
    sources = {f: sha(ROOT/f) for f in SOURCE_FILES}
    if args.resume:
        m = json.loads((output/'manifest.json').read_text('utf-8'))
        require(m['dataset_manifest_sha256'] == digest and m['source_files_sha256'] == sources,
                'Cannot resume with different data or source code')
    else:
        output.mkdir(parents=True,exist_ok=False)
        (output/'sidecars').mkdir()
        (output/'receipts').mkdir()
        m = dict(schema=SCHEMA,completed=False,dataset_manifest_sha256=digest,
                 data=str(data),raw_names=RAW_NAMES,source_files_sha256=sources,
                 training_started=False,test_or_gold_opened=False,games=[])
        write_json(output/'manifest.json',m)
    completed = {}
    jobs = []
    for r in records:
        receipt=output/'receipts'/(r['id']+'.json')
        target=output/'sidecars'/(r['id']+'.npz')
        if args.resume and receipt.exists():
            info=json.loads(receipt.read_text('utf-8'))
            require(sha(target)==info['sha256'] and info['source_shard_sha256']==r['shard_sha256'], 'Invalid resume receipt')
            completed[r['id']]=info
        else:
            require(not target.exists() and not target.with_suffix('.npz.tmp').exists(), 'Unreceipted sidecar exists; preserve and use a fresh output')
            jobs.append((str(data),r,str(target)))
    started=time.perf_counter()
    # Set limits before importing torch in spawned Windows workers. Import-time
    # OpenMP thread pools otherwise allocate per-core stacks in every process.
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    pool=ProcessPoolExecutor(max_workers=args.workers,initializer=worker_init)
    pending={}
    remaining=iter(jobs)
    try:
        for _ in range(args.workers*2):
            job=next(remaining,None)
            if job is not None: pending[pool.submit(build_game,job)]=job
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future)
                info=future.result()
                completed[info['id']]=info
                write_json(output/'receipts'/(info['id']+'.json'),info)
                job=next(remaining,None)
                if job is not None: pending[pool.submit(build_game,job)]=job
                if len(completed)%100==0 or len(completed)==len(records):
                    write_json(output/'progress.json',dict(games=len(completed),total=len(records),seconds=time.perf_counter()-started,training_started=False))
                    print(f'public-context games={len(completed)}/{len(records)}; replay/audit only',flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    m.update(completed=True,games=[completed[r['id']] for r in records],seconds=time.perf_counter()-started)
    write_json(output/'manifest.json',m)
    print(json.dumps(verify(data,output),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
