"""P0 paired full hanchan. Candidate = E5, parent = identical E5 with phase prior."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import e45_followup as f

old, e, arena = f.old, f.e, f.arena
ROOT = old.ROOT
SOURCE = f.OUT / 'confirm'
PIN = '70be3814c7204837391cc730562f9fbc0020cd5d0d18b9197ccde7857db38ad8'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


@torch.inference_mode()
def prepare(check):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arena.TABLES = arena.REWARD_AB_TABLES
    require(e.sha(SOURCE/'manifest.json') == PIN, 'Confirmation manifest changed')
    m = e.load(SOURCE/'manifest.json')
    require(m['base'] == e.sha(e.pool.BASE) and m['mortal'] == e.sha(arena.POOL['mortal'])
            and m['engine'] == e.ENGINE_VERSION and m['rules'] == e.RULE_FLAGS
            and m['torch'] == str(torch.__version__) and m['numpy'] == f.np.__version__
            and m['tables'] == {k:list(v) for k,v in arena.TABLES.items()}, 'Runtime or opponents changed')
    mod = old.b2
    p1, p2 = e.E1/'best.pt', mod.E1B/'best.pt'
    heads, risk = load(p1), load(p2)
    require(risk['e1'] == e.sha(p1) and risk['target'] == 'immediate_legal_ron', 'Risk head mismatch')
    used = set()
    for src in (m, e.load(old.OUT/'manifest.json')):
        for job in src['jobs'].values():
            used.update(job['seeds'])
    for pilot in ('e45_frozen_u10_v1','e45_beta2_frozen_u10_seed3800000000'):
        used.update(e.load(ROOT/'diagnostics'/pilot/'manifest.json')['seeds'])
    models, jobs, audits = {}, {}, {}
    for i, name in enumerate(sorted(m['jobs'])):
        key = m['jobs'][name]['candidate']
        beta = 2 if name.startswith('A') else 1
        info = m['models'][key]
        path = ROOT/info['path']
        require(e.sha(path) == info['sha256'], f'Checkpoint hash mismatch: {key}')
        ck = load(path)
        cfg = ck['config']
        require(cfg == e.load(path.parent/'manifest.json') and ck['update'] == 40
                and cfg['arm'] == 'E5' and cfg['seed'] == info['seed'] and cfg['beta'] == beta
                and cfg['e1'] == e.sha(p1) and cfg['e1b'] == e.sha(p2)
                and cfg['calibration'] == e.sha(mod.CAL), f'Invalid training inputs: {key}')
        base, _ = mod.load_public_checkpoint(e.pool.BASE)
        pred = mod.MixedPredictors(base.width, heads['heads'], risk['risk'], risk['offset'])
        model = mod.E1BPolicy(base, pred, 'E5', scale=cfg['scale'], beta=beta, temperature=cfg['temperature'])
        for layer, k in ((base.actor,'actor'), (model.gate,'gate'), (model.anchor,'anchor')):
            layer.load_state_dict(ck[k])
        model.eval().requires_grad_(False)
        models[key] = model
        # Validate both modes on the same historical inputs before any new game.
        row = e.load(SOURCE/name/'report.json')['games'][0]
        trace = e.load(SOURCE/name/row['trace'])
        trace['learner_seat'] = row['players']['candidate']['seat']
        samples = f.examples(trace)
        states, choices, _ = zip(*samples)
        offset = differences = 0
        for b in f.batches(states):
            actual, weights, scores, logits = model.components(*b)
            prior, w, _, _ = model.components(*b, prior_only=True)
            expected = f.fuse(logits, scores, b[-1], model.prior(b[1]), model.scale, beta)
            require(torch.equal(w, model.prior(b[1])) and torch.equal(expected, prior)
                    and actual.argmax(1).tolist() == list(choices[offset:offset+len(actual)]),
                    f'Historical action or ablation mismatch: {key}')
            offset += len(actual)
            differences += int((actual.argmax(1) != prior.argmax(1)).sum())
        audits[key] = dict(decisions=offset, changes=differences, trace=row['trace'])
        start = (3700135789 if check else 3600135789) + i*10000000
        seeds = [start+j*32771 for j in range(4 if check else 256)]
        require(not used.intersection(seeds) and min(seeds)>max(e.SEEDS)+640, 'Seed collision')
        used.update(seeds)
        jobs[name] = dict(candidate=key, parent=key+'_prior', seeds=seeds)
    require(sum(x['changes'] for x in audits.values())>0, 'No active gate detected')
    sources = {k:e.sha(ROOT/k) for k in m['sources']}
    for file in [Path(__file__), Path(f.__file__), ROOT/'play_match.py', ROOT/'e_outcomes.py']:
        sources[file.name] = e.sha(file)
    return models, dict(jobs=jobs, models={k:m['models'][k] for k in models},
        source=PIN, sources=sources, tables=m['tables'], audits=audits, total=96 if check else 6144,
        modes=dict(candidate='E5 dynamic',parent='same E5 prior_only=True'), check=check)


def initialize(models):
    old.initialize(models)
    for key, agent in list(old.MODELS.items()):
        old.MODELS[key+'_prior'] = e.EAgent(agent.model, prior_only=True)


def block(folder, job, i, seed):
    rows = old.play(folder, job, i, seed)
    e.atomic_json(folder/'blocks'/f'{seed}.verified.json',
                  dict(block=e.sha(folder/'blocks'/f'{seed}.json'),
                       traces=[e.sha(folder/r['trace']) for r in rows]))
    return rows


def cached(folder, seed):
    marker = folder/'blocks'/f'{seed}.verified.json'
    if not marker.exists():
        return None
    rows = old.cached(folder, seed)
    require(rows and e.load(marker) == dict(block=e.sha(folder/'blocks'/f'{seed}.json'),
            traces=[e.sha(folder/r['trace']) for r in rows]), f'Damaged block: {seed}')
    return rows


def run(root, workers, check):
    print('Checking E5 checkpoints and replaying historical actions...', flush=True)
    models, manifest = prepare(check)
    path = root/'manifest.json'
    if path.exists():
        require(e.load(path) == manifest, 'Manifest changed. Use a new output directory.')
    else:
        require(not any(p.name!='run.lock' for p in root.iterdir()), 'Unrecognized output directory')
        e.atomic_json(path, manifest)
    reports = {}
    done = 0
    def progress(state, name):
        e.atomic_json(root/'progress.json', dict(state=state, job=name, games=done, total=manifest['total']))
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(models,)) as pool:
        for name, job in manifest['jobs'].items():
            folder = root/name
            for sub in ('blocks','traces'):
                (folder/sub).mkdir(parents=True, exist_ok=True)
            rows, pending = [], []
            for i, seed in enumerate(job['seeds']):
                previous = cached(folder, seed)
                if previous:
                    rows.extend(previous)
                else:
                    pending.append((i, seed))
            done += len(rows)
            progress('running', name)
            tasks = [pool.submit(block, folder, job, i, seed) for i,seed in pending]
            for task in as_completed(tasks):
                rows.extend(task.result())
                done += 4
                progress('running', name)
                print(name, done, '/', manifest['total'], flush=True)
            rows.sort(key=lambda r:(r['seed'],r['seat']))
            reports[name] = dict(config=job, summary=arena.summary(rows,job['seeds']))
            e.atomic_json(folder/'report.json',dict(**reports[name],games=rows))
    require(done == manifest['total'], 'Missing games')
    e.atomic_json(root/'report.json',dict(jobs=reports,games=done))
    progress('analyzing', 'all')
    # The shared analyzer expects a completed game counter; expose it only in a staging view.
    import tempfile
    import shutil
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        shutil.copyfile(path,stage/'manifest.json')
        e.atomic_json(stage/'progress.json',dict(state='completed'))
        for name in reports:
            (stage/name).mkdir()
            data = e.load(root/name/'report.json')
            for r in data['games']:
                r['trace'] = str(root/name/r['trace'])
            e.atomic_json(stage/name/'report.json', data)
        f.analyze(stage, root/'intervals.json')
    progress('completed','all')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--workers',type=int,choices=range(1,9),default=4)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    root = (args.out or ROOT/'diagnostics'/('p0_check_v1' if args.check else 'p0_e5_dynamic_prior_6144_v1')).resolve()
    print(root,flush=True)
    with old.lock(root):
        run(root,args.workers,args.check)

