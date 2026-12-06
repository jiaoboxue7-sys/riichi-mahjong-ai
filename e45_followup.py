"""Post-hoc paired intervals, same-state E5 ablation, and independent replication."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import evaluate_e45_6144 as old
from e_outcomes import examples
from e_policy import fuse
from e_probe_data import CAL_FILES, replay
from v6_public_policy import collate_public

e, arena = old.e, old.arena
OUT = old.ROOT / 'diagnostics/e45_u40_followup_v1'
METRICS = ('rank', 'first', 'last', 'win', 'deal_in', 'riichi_win',
           'riichi_tsumogiri_loss_per_reach', 'riichi_tsumogiri_loss_per_discard')


def counts(game, trace):
    # Count a double ron only once for the discarder.
    values = np.zeros((2, 11), dtype=np.int64)
    seats = {}
    for side, role in enumerate(arena.ARMS):
        p = game['players'][role]
        seats[p['seat']] = side
        if not p['replay_verified'] or trace['roles'][str(p['seat'])] != role:
            raise ValueError('Replay or role mismatch')
        values[side, :7] = [1, p['rank'], p['rank'] == 1, p['rank'] == 4,
                            p['rounds'], p['wins'], p['deal_ins']]
    reached = set()
    discard = None
    for event in trace['mjai_events']:
        kind, actor = event['type'], event.get('actor')
        if kind == 'start_kyoku':
            reached.clear()
            discard = None
        elif kind == 'reach_accepted' and actor in seats:
            reached.add(actor)
            values[seats[actor], 7] += 1
        elif kind == 'dahai':
            discard = actor if actor in reached and event['tsumogiri'] else None
            if discard is not None:
                values[seats[discard], 9] += 1
        elif kind in ('tsumo', 'ankan', 'kakan', 'daiminkan', 'chi', 'pon'):
            discard = None
        elif kind == 'hora':
            if actor in reached:
                values[seats[actor], 8] += 1
            if discard is not None and event['target'] == discard and actor != discard:
                values[seats[discard], 10] += 1
                discard = None
    return values


def rates(values):
    return values[..., [1, 2, 3, 5, 6, 8, 10, 10]] / values[..., [0, 0, 0, 4, 4, 7, 7, 9]]


def intervals(strata):
    # Resample complete four-seat blocks within each training repeat and table.
    rng = np.random.default_rng(61440)
    total = np.zeros((20000, 2, 11), dtype=np.int64)
    for blocks in strata:
        for start in range(0, len(total), 500):
            indices = rng.integers(len(blocks), size=(500, len(blocks)))
            total[start:start+500] += blocks[indices].sum(axis=1)
    observed = sum(blocks.sum(axis=0) for blocks in strata)
    point = rates(observed)
    draws = rates(total)
    bounds = np.quantile(draws[:, 0] - draws[:, 1], [.025, .975], axis=0)
    return dict(counts=observed.tolist(), metrics={
        key: dict(candidate=float(point[0, i]), parent=float(point[1, i]),
                  delta=float(point[0, i]-point[1, i]), ci95=bounds[:, i].tolist())
        for i, key in enumerate(METRICS)})


def analyze(source, destination):
    manifest = e.load(source / 'manifest.json')
    if e.load(source / 'progress.json')['state'] != 'completed':
        raise ValueError('Evaluation is incomplete')
    output = dict(source=e.sha(source / 'manifest.json'), script=e.sha(__file__),
                  counts_order='matches rank_sum first last rounds wins deal_ins accepted accepted_wins post_reach_tsumogiri post_reach_tsumogiri_losses',
                  bootstrap='20000 paired wall resamples within fixed training repeat and table',
                  jobs={}, comparisons={})
    for code in sorted({name[0] for name in manifest['jobs']}):
        strata = []
        for repeat in (1, 2, 3):
            name = f'{code}_r{repeat}'
            job = manifest['jobs'][name]
            folder = source / name
            report = e.load(folder / 'report.json')
            if report['config'] != job:
                raise ValueError(f'Wrong job: {name}')
            groups = {seed: {} for seed in job['seeds']}
            for g in report['games']:
                trace = e.load(folder / g['trace'])
                block = groups[g['seed']]
                if not trace['completed'] or trace['seed'] != g['seed'] or g['seat'] in block:
                    raise ValueError(f'Invalid trace: {name}')
                block[g['seat']] = (g['table'], counts(g, trace))
            for table in manifest['tables']:
                blocks = []
                for block in groups.values():
                    if set(block) != set(range(4)) or len({v[0] for v in block.values()}) != 1:
                        raise ValueError('Unpaired game block')
                    if block[0][0] == table:
                        blocks.append(sum(v[1] for v in block.values()))
                if len(blocks)*4 != len(groups):
                    raise ValueError('Unbalanced opponent tables')
                strata.append(np.stack(blocks))
            output['jobs'][name] = intervals(strata[-4:])
            print(name, 'verified', flush=True)
        entry = intervals(strata)
        output['comparisons'][code] = entry
        print(code, entry['metrics']['rank'], flush=True)
    e.atomic_json(destination, output)


def verified_models():
    torch.set_num_threads(1)
    manifest = e.load(old.OUT / 'manifest.json')
    models, hashes, training = old.load_models()
    if hashes != manifest['models'] or e.sha(e.pool.BASE) != manifest['base']:
        raise ValueError('Model mismatch with original tournament')
    for name, digest in manifest['sources'].items():
        if e.sha(old.ROOT / name) != digest:
            raise ValueError(f'Changed source: {name}')
    if (manifest['engine'] != e.ENGINE_VERSION or manifest['rules'] != e.RULE_FLAGS
            or manifest['mortal'] != e.sha(arena.POOL['mortal'])
            or manifest['torch'] != str(torch.__version__) or manifest['numpy'] != np.__version__):
        raise ValueError('Runtime or opponent mismatch')
    return models, training, manifest


def batches(states):
    for offset in range(0, len(states), 64):
        yield collate_public(states[offset:offset+64])


@torch.inference_mode()
def ablate():
    models, _, manifest = verified_models()
    calibration = [s for i, path in enumerate(CAL_FILES)
                   for s, _, _ in replay(path, 2510000000+i)]
    output = dict(script=e.sha(__file__), source=e.sha(old.OUT / 'manifest.json'),
                  calibration=[e.sha(p) for p in CAL_FILES], jobs={})
    for name, job in manifest['jobs'].items():
        if name[0] not in 'AB':
            continue
        model = models[job['candidate']]
        mean = torch.cat([model.components(*batch)[1] for batch in batches(calibration)]).mean(0)
        folder = old.OUT / name
        states, actions, traces = [], [], {}
        # First four wall blocks cover all four tables, each with all four seats.
        for game in e.load(folder / 'report.json')['games']:
            if game['seed'] not in job['seeds'][:4]:
                continue
            path = folder / game['trace']
            trace = e.load(path)
            traces[path.name] = e.sha(path)
            trace['learner_seat'] = game['players']['candidate']['seat']
            for state, choice, _ in examples(trace):
                states.append(state)
                actions.append(choice)
        if len(traces) != 16:
            raise ValueError('Incomplete ablation panel')
        changes = dict(prior=0, mean=0, equal=0, base=0)
        offset = 0
        for batch in batches(states):
            mixed, weights, scores, base = model.components(*batch)
            actual = mixed.argmax(1)
            if actual.tolist() != actions[offset:offset+len(actual)]:
                raise ValueError(f'Frozen policy differs from saved actions: {name} at {offset}')
            offset += len(actual)
            for label, w in [('prior', model.prior(batch[1])), ('mean', mean.expand_as(weights)),
                             ('equal', torch.full_like(weights, 1/3)), ('base', weights)]:
                beta = 0. if label == 'base' else model.beta
                alternative = fuse(base, scores, batch[-1], w, model.scale, beta).argmax(1)
                changes[label] += int((alternative != actual).sum())
        output['jobs'][name] = dict(states=len(states), changes=changes, mean=mean.tolist(), traces=traces)
        print(name, len(states), changes, flush=True)
    e.atomic_json(OUT / 'ablation.json', output)


def schedule(training, previous):
    used = set(training)
    for job in list(old.plan(False, training).values()) + list(previous['jobs'].values()):
        used.update(job['seeds'])
    jobs = {}
    for code in 'AB':
        for repeat in (1, 2, 3):
            name = f'{code}_r{repeat}'
            start = 4200000000 + 10000000 * len(jobs)
            seeds = [start + i*15401 for i in range(512)]
            if used.intersection(seeds) or max(seeds) >= 2**32:
                raise ValueError('Seed collision')
            used.update(seeds)
            jobs[name] = dict(previous['jobs'][name], seeds=seeds)
    return jobs


def confirm(root, workers, check):
    models, training, previous = verified_models()
    jobs = schedule(training, previous)
    if check:
        jobs = {'A_r1': dict(jobs['A_r1'], seeds=list(range(3999999800, 3999999804)))}
    total = 4 * sum(len(job['seeds']) for job in jobs.values())
    arena.TABLES = arena.REWARD_AB_TABLES
    config = dict(previous, jobs=jobs, total=total, followup=e.sha(__file__))
    path = root / 'manifest.json'
    if path.exists():
        if e.load(path) != config:
            raise ValueError('Resume manifest mismatch')
    elif any(p.name != 'run.lock' for p in root.iterdir()):
        raise ValueError('Missing manifest')
    else:
        e.atomic_json(path, config)
    reports = {}
    done = 0
    with ProcessPoolExecutor(workers, initializer=old.initialize, initargs=(models,)) as pool:
        for name, job in jobs.items():
            folder = root / name
            for sub in ('traces', 'blocks'):
                (folder / sub).mkdir(parents=True, exist_ok=True)
            rows, pending = [], []
            for index, seed in enumerate(job['seeds']):
                block = old.cached(folder, seed)
                if block:
                    rows.extend(block)
                else:
                    pending.append((index, seed))
            done += len(rows)

            def log():
                e.atomic_json(root / 'progress.json', dict(state='running', job=name, games=done, total=total))
                print(name, len(rows), f'{done}/{total}', flush=True)

            log()
            tasks = [pool.submit(old.play, folder, job, i, seed) for i, seed in pending]
            for task in as_completed(tasks):
                block = task.result()
                rows.extend(block)
                done += len(block)
                log()
            rows.sort(key=lambda g: (g['seed'], g['seat']))
            reports[name] = dict(config=job, summary=arena.summary(rows, job['seeds']))
            e.atomic_json(folder / 'report.json', dict(**reports[name], games=rows))
    e.atomic_json(root / 'report.json', dict(jobs=reports, games=done))
    e.atomic_json(root / 'progress.json', dict(state='completed', games=done, total=total))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['stats', 'ablate', 'confirm', 'check', 'summary'])
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    root = OUT / 'confirm'
    OUT.mkdir(exist_ok=True)
    if args.stage == 'check':
        with TemporaryDirectory() as temp:
            with old.lock(Path(temp)):
                confirm(Path(temp), args.workers, True)
    elif args.stage == 'confirm':
        with old.lock(root):
            confirm(root, args.workers, False)
            analyze(root, root / 'intervals.json')
    elif args.stage == 'summary':
        with old.lock(root):
            analyze(root, root / 'intervals.json')
    else:
        with old.lock(OUT):
            if args.stage == 'stats':
                analyze(old.OUT, OUT / 'intervals.json')
            else:
                ablate()


if __name__ == '__main__':
    main()
