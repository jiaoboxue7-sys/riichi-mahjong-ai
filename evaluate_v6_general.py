"""Compare two frozen V6 players at the same tables with balanced seat swaps."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS
from evaluate_external_mortal import print_progress, summarize
from full_policy import FullPolicyAgent
from mortal_bridge import MortalBridge
from play_match import match_result, replay_match
from style_opponents import CallingAgent, CautiousAgent
from train_v6_general import BASE, POOL, ROOT, V5
from train_v6_value_stage4 import atomic_json, sha
from v6_public_context import encode_public
from v6_public_policy import PublicContextAgent


# Each table contributes equally. V4-B, Cautious and Calling are held out of this training run.
TABLES = {
    'two_mortal': ('mortal', 'mortal'),
    'v5_historical': ('v5', 'historical_v6'),
    'two_v4b': ('v4b', 'v4b'),
    'cautious_calling': ('cautious', 'calling'),
}
REWARD_AB_TABLES = {
    'kobalab_manue': ('kobalab', 'manue'),
    'phoenix_mortal': ('phoenix', 'mortal'),
    'two_mortal': ('mortal', 'mortal'),
    'cautious_calling': ('cautious', 'calling'),
}
ARMS = ('candidate', 'parent')
AGENTS = {}


def seating(index, seat):
    block, table_index = divmod(index, len(TABLES))
    table = list(TABLES)[table_index]
    # XOR pairs the four seats into two disjoint pairs. Switching the learner
    # between partners preserves both observers' exact seats on the same wall.
    partner = seat ^ (1 + block % 3)
    others = sorted({0, 1, 2, 3} - {seat, partner})
    names = TABLES[table]
    if (block // 3 + min(seat, partner)) % 2:
        names = names[::-1]
    return table, {seat: 'candidate', partner: 'parent', **dict(zip(others, names))}


def initialize(checkpoints, tables=None):
    global TABLES
    if tables is not None:
        TABLES = tables
    if 'kobalab_manue' in TABLES:
        from external_opponents import NodeOpponent, PhoenixDiscard
        AGENTS.update(kobalab=NodeOpponent('kobalab'), manue=NodeOpponent('manue'),
                      phoenix=PhoenixDiscard())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in ('candidate', 'parent', 'historical_v6'):
        AGENTS[name] = PublicContextAgent(checkpoints[name])
    for name in ('v5', 'v4b'):
        AGENTS[name] = FullPolicyAgent(checkpoint=checkpoints[name])
    AGENTS.update(cautious=CautiousAgent(), calling=CallingAgent())


def play_match(index, seed, seat, output):
    table, roles = seating(index, seat)
    event_agents = {p: MortalBridge(p) for p, role in roles.items() if role == 'mortal'}
    for p, role in roles.items():
        if role in ('kobalab', 'manue'):
            AGENTS[role].reset()
            event_agents[p] = AGENTS[role]
    actions = []
    audit = defaultdict(Counter)
    audit_enabled = (index // len(TABLES)) % 8 == 0
    game = MatchAdapter(seed)
    while not game.env.done():
        if game.steps >= 20000:
            raise RuntimeError(f'Incomplete game: seed={seed}, seat={seat}')
        views = game.views()
        choices = {}
        for pid, view in views.items():
            if pid in event_agents:
                choices[pid] = event_agents[pid].choose(view, game.env.mjai_log)
            elif len(view.candidates) == 1:
                choices[pid] = 0
            else:
                choices[pid] = AGENTS[roles[pid]].choose(view)
                if pid == seat and audit_enabled and len(encode_public(view).indices) > 1:
                    other = AGENTS['parent'].choose(view)
                    picked = view.candidates[choices[pid]]
                    alternate = view.candidates[other]
                    tags = ['all']
                    if view.round_wind == 1:
                        leader = min(range(4), key=lambda p: (-view.scores[p], p))
                        tags.append('south_leading' if leader == seat else 'south_chasing')
                    for tag in tags:
                        audit[tag].update(states=1, changed=int(picked.key() != alternate.key()),
                                          type_changed=int(picked.kind != alternate.kind))
                        if picked.key() != alternate.key():
                            audit[tag][f'{alternate.kind}->{picked.kind}'] += 1
        actions.append({str(p): views[p].candidates[i].key() for p, i in choices.items()})
        game.step(choices)
    result = match_result(game)
    trace = output / 'traces' / f'{seed}_{seat}.json'
    record = dict(format_version=1, engine=f'riichienv=={ENGINE_VERSION}', mode='4p-red-half',
                  rule_flags=RULE_FLAGS, seed=seed, roles=roles, completed=True, actions=actions,
                  result=result, mjai_events=game.env.mjai_log)
    trace.write_text(json.dumps(record), encoding='utf8')
    if replay_match(trace) != result:
        raise RuntimeError(f'Replay mismatch: {trace.name}')
    rows = {}
    for p, arm in roles.items():
        if arm in ARMS:
            rows[arm] = dict(seed=seed, seat=p, rank=result['ranks'][p], score=result['scores'][p],
                             rounds=result['rounds'], wins=result['wins'][p],
                             deal_ins=result['deal_in_rounds'][p], replay_verified=True)
    return dict(seed=seed, seat=seat, table=table, players=rows, trace=str(trace.relative_to(output)),
                decision_audit=audit)


def play_seed(job):
    index, seed, output = job
    path = output / 'blocks' / f'{seed}.json'
    if path.exists():
        rows = json.loads(path.read_text(encoding='utf8'))
        if all((output / row['trace']).is_file() for row in rows) and len(rows) == 4:
            return rows
    rows = [play_match(index, seed, seat, output) for seat in range(4)]
    atomic_json(path, rows)
    return rows


def evaluate_blocks(jobs, paths, workers):
    # Count the current process as a worker; each imported PyTorch runtime
    # is sizeable on Windows, even when only the coordinator is active.
    initialize(paths)
    if workers == 1:
        yield from map(play_seed, jobs)
        return
    with ProcessPoolExecutor(max_workers=workers - 1, initializer=initialize, initargs=(paths, TABLES)) as pool:
        background = {i: pool.submit(play_seed, job) for i, job in enumerate(jobs)
                      if (i + i // len(TABLES)) % workers}
        for i, job in enumerate(jobs):
            yield background[i].result() if i in background else play_seed(job)


def summary(rows, seeds):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row['seed']].append(row)
    if set(by_seed) != set(seeds):
        raise ValueError('Evaluation seed set is incomplete')
    differences = defaultdict(list)
    for index, seed in enumerate(seeds):
        items = by_seed[seed]
        if len(items) != 4 or {row['seat'] for row in items} != set(range(4)):
            raise ValueError('Missing or duplicate seat')
        diffs = []
        for row in items:
            table, roles = seating(index, row['seat'])
            current, parent = (row['players'][arm] for arm in ARMS)
            if (row['table'] != table or any(roles[r['seat']] != arm or r['seed'] != seed
                                             or not r['replay_verified']
                                             for arm, r in row['players'].items())):
                raise ValueError('Invalid table, seats, seed or replay')
            diffs.append([current['rank'] - parent['rank'], current['score'] - parent['score'],
                          int(current['rank'] == 1) - int(parent['rank'] == 1),
                          int(current['rank'] == 4) - int(parent['rank'] == 4)])
        differences[table].append(np.mean(diffs, axis=0))
    rng = np.random.default_rng(29471)
    bootstrap = []
    for table in TABLES:
        blocks = np.asarray(differences[table])
        bootstrap.append(blocks[rng.integers(len(blocks), size=(20000, len(blocks)))].mean(axis=1))
    low, high = np.quantile(np.mean(bootstrap, axis=0), [.025, .975], axis=0)
    metrics = ('mean_rank', 'mean_score', 'first_rate', 'last_rate')
    overall = {arm: summarize([r['players'][arm] for r in rows]) for arm in ARMS}
    by_table = {t: {arm: summarize([r['players'][arm] for r in rows if r['table'] == t])
                    for arm in ARMS} for t in TABLES}
    interval = {k: dict(delta=overall['candidate'][k] - overall['parent'][k],
                        ci95=[float(lo), float(hi)]) for k, lo, hi in zip(metrics, low, high)}
    audits = defaultdict(Counter)
    for row in rows:
        for tag, counts in row['decision_audit'].items():
            audits[tag].update(counts)
    return dict(overall=overall, by_table=by_table, candidate_minus_parent=interval, decision_audit=audits)


def main():
    global TABLES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--parent', type=Path, default=BASE)
    parser.add_argument('--reward-ab-tables', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed-base', required=True, type=int)
    parser.add_argument('--seeds', type=int, default=128)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if (args.workers < 1 or args.seeds < 4 or args.seeds % 4 or args.seed_base < 0
            or args.seed_base + (args.seeds - 1) * 104729 >= 2**32):
        parser.error('Provide a positive multiple of four seeds in uint32 range and at least one worker')
    if args.reward_ab_tables:
        TABLES = REWARD_AB_TABLES
    paths = dict(candidate=args.checkpoint.resolve(), parent=args.parent.resolve(), historical_v6=POOL['historical_v6'],
                 mortal=POOL['mortal'], v5=V5, v4b=ROOT / 'tenhou_imitation_v4_B/best.pth')
    seeds = [args.seed_base + i * 104729 for i in range(args.seeds)]
    manifest = dict(checkpoints={k: dict(path=str(v), sha256=sha(v)) for k, v in paths.items()},
                    tables={name: list(pair) for name, pair in TABLES.items()}, seeds=seeds,
                    engine=ENGINE_VERSION, rules=RULE_FLAGS, mode='4p-red-half', torch=str(torch.__version__),
                    numpy=np.__version__, setup='candidate and parent share each table and swap seats',
                    primary='equal-table mean of candidate rank minus parent rank',
                    uncertainty='20000 seed-cluster bootstrap samples stratified by table; percentile 95%',
                    decision_audit='candidate legal decisions with multiple distinct choices; one in eight seed blocks per table',
                    source_sha256={name: sha(ROOT / name) for name in (
                        Path(__file__).name, 'train_v6_general.py', 'style_opponents.py', 'match_agents.py',
                        'evaluate_external_mortal.py', 'play_match.py', 'mortal_bridge.py', 'env_adapter.py',
                        'full_policy.py', 'v6_public_policy.py', 'v6_public_context.py')})
    if args.reward_ab_tables:
        for file in ('external_opponents.py', 'external_opponents.js'):
            manifest['source_sha256'][file] = sha(ROOT / file)
        for folder in ('manue', 'kobalab', 'phoenix_discard'):
            for path in sorted((ROOT / 'external_models' / folder).rglob('*')):
                if path.is_file() and '.git' not in path.parts:
                    manifest['source_sha256'][str(path.relative_to(ROOT))] = sha(path)
    if args.resume:
        if json.loads((args.output / 'manifest.json').read_text(encoding='utf8')) != manifest:
            raise ValueError('Cannot resume a different evaluation')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for directory in ('traces', 'blocks'):
            (args.output / directory).mkdir()
        atomic_json(args.output / 'manifest.json', manifest)
    jobs = [(i, seed, args.output.resolve()) for i, seed in enumerate(seeds)]
    rows, candidate_rows = [], []
    for block in evaluate_blocks(jobs, paths, args.workers):
        for row in block:
            rows.append(row)
            candidate = row['players']['candidate']
            candidate_rows.append(candidate)
            print_progress(candidate, summarize(candidate_rows), len(jobs) * 4)
        atomic_json(args.output / 'progress.json', dict(completed=len(rows), total=len(jobs) * 4))
    scores = summary(rows, seeds)
    atomic_json(args.output / 'report.json', dict(manifest=manifest, summary=scores, games=rows))
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == '__main__':
    main()
