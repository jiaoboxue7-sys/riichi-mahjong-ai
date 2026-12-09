"""Matched E7C versus E7B evaluation, with independent shared walls and resume."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import evaluate_e7 as e7

e, arena, old = e7.e, e7.arena, e7.old
PAIR = {'candidate': 'candidate', 'parent': 'parent'}


def models_for(repeat):
    c, ch = e7.load_models(repeat, 'C')
    b, bh = e7.load_models(repeat, 'B')
    return {'candidate': c['candidate'], 'parent': b['candidate']}, {
        'candidate_E7C': ch['candidate'], 'parent_E7B': bh['candidate']}


def init_worker(repeat):
    models, _ = models_for(repeat)
    old.initialize(models)


def run(workers, check):
    root = e.ROOT / 'diagnostics' / ('e7c_vs_e7b_check_v1' if check else 'e7c_vs_e7b_512_v1')
    root.mkdir(parents=True, exist_ok=True)
    arena.TABLES = arena.REWARD_AB_TABLES
    count = 4 if check else 128
    seeds = [3300000000 + i * 104729 for i in range(count)]
    with old.lock(root):
        for repeat in ((1,) if check else (1, 2, 3)):
            folder = root / f'r{repeat}'
            for sub in ('blocks', 'traces'):
                (folder / sub).mkdir(parents=True, exist_ok=True)
            models, hashes = models_for(repeat)
            del models
            manifest = dict(models=hashes, seeds=seeds, tables=arena.REWARD_AB_TABLES,
                            comparison='E7C minus E7B; shared wall and rotated seats',
                            engine=e.ENGINE_VERSION, rules=e.RULE_FLAGS,
                            evaluator=e.sha(__file__), source=e.sha(e7.__file__),
                            trainer=e.sha(e7.adaptive.__file__))
            manifest = __import__('json').loads(__import__('json').dumps(manifest))
            mp = folder / 'manifest.json'
            if mp.exists() and e.load(mp) != manifest:
                raise ValueError(f'Manifest mismatch: {mp}')
            if not mp.exists():
                e.atomic_json(mp, manifest)
            blocks, pending = {}, []
            for index, seed in enumerate(seeds):
                cached = old.cached(folder, seed)
                if cached:
                    blocks[seed] = cached
                else:
                    pending.append((index, seed))
            print(f'r{repeat}: {len(blocks)*4}/{count*4} games', flush=True)
            if pending:
                with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(repeat,)) as pool:
                    futures = {pool.submit(old.play, folder, PAIR, index, seed): seed for index, seed in pending}
                    for future in as_completed(futures):
                        blocks[futures[future]] = future.result()
                        print(f'r{repeat}: {len(blocks)*4}/{count*4} games', flush=True)
            rows = [row for seed in seeds for row in blocks[seed]]
            summary = arena.summary(rows, seeds)
            e.atomic_json(folder / 'report.json', dict(manifest=manifest, summary=summary, games=rows))
            print(f'r{repeat} E7C minus E7B: {summary["candidate_minus_parent"]}', flush=True)
    print('Evaluation complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    e7.torch.set_num_threads(1)
    run(args.workers, args.check)
