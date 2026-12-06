"""Frozen update-40 E4/E5 tournament. Repeat the command to resume."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import train_e1b_gate as b1
import train_e1b_gate_beta2 as b2
from v6_public_policy import load_public_checkpoint

e = b2.e
arena = e.arena
ROOT = e.ROOT
OUT = ROOT / 'diagnostics/e45_u40_6144_v1'
PAIRS = {'A': ('E5b2', 'E4b2'), 'B': ('E5b1', 'E4b1'),
         'C': ('E5b2', 'E5b1'), 'D': ('E4b2', 'E4b1')}
MODELS = {}


@contextmanager
def lock(root):
    import msvcrt
    root.mkdir(exist_ok=True)
    with (root / 'run.lock').open('a+b') as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('Another evaluation is using this directory') from exc
        yield


def load_models():
    ck, risk, cal = b2.verified()
    models, hashes = {}, {}
    train_seeds = set()
    for repeat, seed in enumerate(e.SEEDS[:3], 1):
        for beta, mod in ((1, b1), (2, b2)):
            for arm in ('E4', 'E5'):
                key = f'{arm}b{beta}_r{repeat}'
                folder = ROOT / 'rl_runs' / f'{mod.VERSION}_{arm}_{seed}'
                path = folder / 'policy_0040.pt'
                config = e.settings(arm, seed)
                config.update(beta=float(beta), scale=cal['scale'], variant=mod.VERSION,
                              entry=e.sha(mod.__file__), adapter=e.sha(ROOT / 'e1b_policy.py'),
                              calibration=e.sha(mod.CAL), e1b=e.sha(mod.E1B / 'best.pt'))
                saved = torch.load(path, map_location='cpu', weights_only=True)
                history = e.load(folder / 'history.json')
                games = [g for u in history for g in u['games']]
                if (saved['update'] != 40 or saved['config'] != config
                        or e.load(folder / 'manifest.json') != config
                        or [u['update'] for u in history] != list(range(1, 41))
                        or any(u['metrics']['rejected'] or len(u['games']) != 16 for u in history)
                        or [g['seed'] for g in games] != list(range(seed, seed + 640))
                        or not all(g['replay_verified'] for g in games)):
                    raise ValueError(f'Invalid training run: {folder}')
                train_seeds.update(g['seed'] for g in games)
                base, _ = load_public_checkpoint(e.pool.BASE)
                pred = mod.MixedPredictors(base.width, ck['heads'], risk['risk'], risk['offset'])
                model = mod.E1BPolicy(base, pred, arm, scale=cal['scale'], beta=float(beta))
                for layer, name in ((model.base.actor, 'actor'), (model.gate, 'gate'), (model.anchor, 'anchor')):
                    layer.load_state_dict(saved[name])
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise ValueError(f'Nonfinite weights: {path}')
                models[key] = model.eval().requires_grad_(False)
                hashes[key] = dict(path=str(path.relative_to(ROOT)), sha256=e.sha(path), seed=seed)
    return models, hashes, train_seeds


def plan(check, train_seeds):
    jobs = {}
    used = set(train_seeds)
    for pilot in ('e45_frozen_u10_v1', 'e45_beta2_frozen_u10_seed3800000000'):
        used.update(e.load(ROOT / 'diagnostics' / pilot / 'manifest.json')['seeds'])
    for code, pair in PAIRS.items():
        for repeat in (1, 2, 3):
            start = 4000000000 + len(jobs) * 128 * 104729
            seeds = [start + i * 104729 for i in range(128)]
            if used.intersection(seeds) or max(seeds) >= 2**32:
                raise ValueError('Evaluation seed collision or overflow')
            used.update(seeds)
            jobs[f'{code}_r{repeat}'] = dict(candidate=f'{pair[0]}_r{repeat}',
                                            parent=f'{pair[1]}_r{repeat}', seeds=seeds)
    if check:
        return {'check': dict(candidate='E5b2_r3', parent='E4b2_r3',
                              seeds=list(range(3999999900, 3999999904)))}
    return jobs


def initialize(models):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arena.TABLES = arena.REWARD_AB_TABLES
    MODELS.update({key: e.EAgent(model) for key, model in models.items()})
    arena.AGENTS.update(kobalab=e.pool.NodeOpponent('kobalab'), manue=e.pool.NodeOpponent('manue'),
                        phoenix=e.pool.PhoenixDiscard(), cautious=arena.CautiousAgent(),
                        calling=arena.CallingAgent())


def play(folder, pair, index, seed):
    for role in arena.ARMS:
        arena.AGENTS[role] = MODELS[pair[role]]
    rows = [arena.play_match(index, seed, seat, folder) for seat in range(4)]
    e.atomic_json(folder / 'blocks' / f'{seed}.json', rows)
    return rows


def cached(folder, seed):
    path = folder / 'blocks' / f'{seed}.json'
    if not path.exists():
        return []
    rows = e.load(path)
    if len(rows) != 4 or {r['seat'] for r in rows} != set(range(4)):
        raise ValueError(f'Invalid block: {path}')
    for row in rows:
        trace = folder / 'traces' / f"{seed}_{row['seat']}.json"
        if (row['seed'] != seed or folder / row['trace'] != trace
                or not all(row['players'][k]['replay_verified'] for k in arena.ARMS)):
            raise ValueError(f'Invalid game: {path}')
        if not trace.is_file() or not trace.stat().st_size:
            return []
    return rows


def run(root, workers, check):
    torch.set_num_threads(1)
    arena.TABLES = arena.REWARD_AB_TABLES
    print('Checking 12 update-40 checkpoints...', flush=True)
    models, hashes, training = load_models()
    jobs = plan(check, training)
    total = sum(len(job['seeds']) * 4 for job in jobs.values())
    sources = [Path(__file__), Path(arena.__file__), Path(e.__file__)]
    sources += [ROOT / name for name in ('e_policy.py', 'e_gate_features.py', 'e1b_policy.py',
                'v6_public_policy.py', 'v6_public_context.py', 'env_adapter.py', 'mortal_bridge.py',
                'external_opponents.py', 'external_opponents.js', 'style_opponents.py',
                'match_agents.py', 'evaluate_external_mortal.py', 'train_e1b.py')]
    for name in ('manue', 'kobalab', 'phoenix_discard'):
        sources.extend(p for p in (ROOT / 'external_models' / name).rglob('*')
                       if p.is_file() and '.git' not in p.parts)
    manifest = dict(jobs=jobs, models=hashes, update=40, total=total,
                    sources={str(p.resolve().relative_to(ROOT)): e.sha(p) for p in sources},
                    base=e.sha(e.pool.BASE), mortal=e.sha(arena.POOL['mortal']),
                    engine=e.ENGINE_VERSION, rules=e.RULE_FLAGS, torch=str(torch.__version__),
                    numpy=np.__version__, tables={k:list(v) for k,v in arena.TABLES.items()})
    manifest = json.loads(json.dumps(manifest))
    config = root / 'manifest.json'
    if config.exists():
        if e.load(config) != manifest:
            raise ValueError('Manifest changed. Refusing to mix results.')
    elif any(p.name != 'run.lock' for p in root.iterdir()):
        raise ValueError('Missing manifest in nonempty output directory')
    else:
        e.atomic_json(config, manifest)
    rows = {name: [] for name in jobs}
    pending = {name: [] for name in jobs}
    for name, job in jobs.items():
        folder = root / name
        for sub in ('blocks', 'traces'):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        for i, seed in enumerate(job['seeds']):
            block = cached(folder, seed)
            if block:
                rows[name].extend(block)
            else:
                pending[name].append((i, seed))

    def progress(name, state='running'):
        done = sum(map(len, rows.values()))
        e.atomic_json(root / 'progress.json', dict(state=state, job=name, games=done, total=total,
                                                  by_job={k:len(v) for k,v in rows.items()}))
        print(f'{name} {len(rows[name])}/{4*len(jobs[name]["seeds"])} | {done}/{total}', flush=True)

    reports = {}
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(models,)) as pool:
        for name, job in jobs.items():
            folder = root / name
            progress(name)
            futures = [pool.submit(play, folder, job, i, seed) for i, seed in pending[name]]
            for future in as_completed(futures):
                rows[name].extend(future.result())
                progress(name)
            rows[name].sort(key=lambda r:(r['seed'], r['seat']))
            summary = arena.summary(rows[name], job['seeds'])
            reports[name] = dict(config=job, summary=summary)
            e.atomic_json(folder / 'report.json', dict(**reports[name], games=rows[name]))
    comparisons = {}
    if not check:
        for code, pair in PAIRS.items():
            deltas = [reports[f'{code}_r{i}']['summary']['candidate_minus_parent']['mean_rank']['delta']
                      for i in (1, 2, 3)]
            comparisons[code] = dict(candidate=pair[0], parent=pair[1], rank_deltas=deltas,
                                     mean_rank_delta=sum(deltas)/3)
    e.atomic_json(root / 'report.json', dict(games=total, jobs=reports, comparisons=comparisons))
    progress(name, 'completed')
    print(comparisons or 'Smoke test passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--check', action='store_true', help='16 temporary games, no formal seeds')
    args = parser.parse_args()
    if args.check:
        with TemporaryDirectory() as temp:
            with lock(Path(temp)):
                run(Path(temp), args.workers, True)
    else:
        with lock(OUT):
            run(OUT, args.workers, False)
