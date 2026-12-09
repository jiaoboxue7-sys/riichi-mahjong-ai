"""Resume the frozen E7 evaluation with independent seed blocks in workers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate_e7 as e7
import resume_e7_evaluation as compat

e, arena, old = e7.e, e7.arena, e7.old
PAIR = {'candidate': 'candidate', 'parent': 'parent'}


def init_worker(repeat, variant):
    models, _ = e7.load_models(repeat, variant)
    old.initialize(models)


def job_manifest(repeat, variant, hashes):
    start = 3100000000 + ((repeat - 1) * 3 + 'ABC'.index(variant)) * 1000000
    return dict(models=hashes, seeds=[start + i * 104729 for i in range(128)],
                tables=arena.REWARD_AB_TABLES,
                comparison='E7 against independently trained E5 beta=2, same table',
                engine=e.ENGINE_VERSION, rules=e.RULE_FLAGS,
                script=e.sha(e7.__file__), training_script=e.sha(e7.adaptive.__file__))


def run(workers):
    root = e7.OUT / 'formal'
    # Windows worker processes initialize their own globals. The coordinator
    # also needs the evaluation tables when validating and summarizing results.
    arena.TABLES = arena.REWARD_AB_TABLES
    with old.lock(root):
        for repeat in (1, 2, 3):
            for variant in 'ABC':
                name = f'E7{variant}_r{repeat}'
                folder = root / name
                for sub in ('blocks', 'traces'):
                    (folder / sub).mkdir(parents=True, exist_ok=True)
                models, hashes = e7.load_models(repeat, variant)
                del models
                manifest = job_manifest(repeat, variant, hashes)
                mp = folder / 'manifest.json'
                if mp.exists():
                    if compat.load_manifest_compat(mp) != manifest:
                        raise ValueError(f'Evaluation manifest mismatch: {mp}')
                else:
                    e.atomic_json(mp, manifest)
                blocks, pending = {}, []
                for index, seed in enumerate(manifest['seeds']):
                    cached = old.cached(folder, seed)
                    if cached:
                        blocks[seed] = cached
                    else:
                        pending.append((index, seed))
                print(f'{name} {len(blocks)*4} / 512', flush=True)
                report_path = folder / 'report.json'
                if not pending and report_path.exists():
                    report = e.load(report_path)
                    print(name, report['summary']['candidate_minus_parent'], flush=True)
                    continue
                if pending:
                    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                                             initargs=(repeat, variant)) as pool:
                        futures = {pool.submit(old.play, folder, PAIR, index, seed): seed
                                   for index, seed in pending}
                        for future in as_completed(futures):
                            seed = futures[future]
                            blocks[seed] = future.result()
                            print(f'{name} {len(blocks)*4} / 512', flush=True)
                rows = [row for seed in manifest['seeds'] for row in blocks[seed]]
                summary = arena.summary(rows, manifest['seeds'])
                e.atomic_json(report_path, dict(manifest=manifest, summary=summary, games=rows))
                print(name, summary['candidate_minus_parent'], flush=True)
    print('E7 evaluation completed', flush=True)


def verify():
    """Replay two previously completed blocks in separate worker processes."""
    folder = e7.OUT / 'formal' / 'E7A_r1'
    saved = e.load(folder / 'manifest.json')
    with TemporaryDirectory(prefix='e7_parallel_verify_') as temp:
        out = Path(temp)
        (out / 'blocks').mkdir()
        (out / 'traces').mkdir()
        with ProcessPoolExecutor(max_workers=2, initializer=init_worker, initargs=(1, 'A')) as pool:
            futures = [pool.submit(old.play, out, PAIR, i, seed)
                       for i, seed in enumerate(saved['seeds'][:2])]
            for i, future in enumerate(futures):
                actual = future.result()
                expected = old.cached(folder, saved['seeds'][i])
                if actual != expected:
                    raise AssertionError(f'Parallel replay differs for seed {saved["seeds"][i]}')
        print('Verified: 2 seed blocks, 8 paired records match saved serial results.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=2)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    e7.torch.set_num_threads(1)
    if args.verify:
        verify()
    else:
        run(args.workers)
