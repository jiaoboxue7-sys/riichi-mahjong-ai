"""Frozen E5 vs E4, beta=2, update 10. Resume complete seed blocks only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from train_e1b_gate_beta2 import CAL, E1B, VERSION, E1BPolicy, MixedPredictors, e, verified
from v6_public_policy import load_public_checkpoint

arena = e.arena
OUT = e.ROOT / 'diagnostics/e45_beta2_frozen_u10_seed3800000000'
SEEDS = [3800000000 + i * 104729 for i in range(128)]
FILES = {arm: e.ROOT / 'rl_runs' / f'{VERSION}_{arm}_2600000000' / 'policy_0010.pt'
         for arm in ('E5', 'E4')}


def initialize(ck, risk, cal, hashes):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arena.TABLES = arena.REWARD_AB_TABLES
    for role, arm in zip(('candidate', 'parent'), ('E5', 'E4')):
        path = FILES[arm]
        saved = torch.load(path, map_location='cpu', weights_only=True)
        expected = e.settings(arm, 2600000000)
        expected.update(beta=2., scale=cal['scale'], variant=VERSION,
                        entry=e.sha(e.ROOT / 'train_e1b_gate_beta2.py'),
                        adapter=e.sha(e.ROOT / 'e1b_policy.py'),
                        calibration=e.sha(CAL), e1b=e.sha(E1B / 'best.pt'))
        if (saved['update'] != 10 or saved['config'] != expected
                or e.load(path.parent / 'manifest.json') != expected or e.sha(path) != hashes[arm]):
            raise ValueError(f'Incompatible checkpoint: {path}')
        base, _ = load_public_checkpoint(e.pool.BASE)
        pred = MixedPredictors(base.width, ck['heads'], risk['risk'], risk['offset'])
        model = E1BPolicy(base, pred, arm, scale=cal['scale'], beta=2.)
        for layer, key in ((model.base.actor, 'actor'), (model.gate, 'gate'), (model.anchor, 'anchor')):
            layer.load_state_dict(saved[key])
        arena.AGENTS[role] = e.EAgent(model.eval().requires_grad_(False))
    arena.AGENTS.update(kobalab=e.pool.NodeOpponent('kobalab'), manue=e.pool.NodeOpponent('manue'),
                        phoenix=e.pool.PhoenixDiscard(), cautious=arena.CautiousAgent(),
                        calling=arena.CallingAgent())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--check', action='store_true', help='Four temporary games on separate seeds')
    args = parser.parse_args()
    torch.set_num_threads(1)
    arena.TABLES = arena.REWARD_AB_TABLES
    hashes = {arm: e.sha(path) for arm, path in FILES.items()}
    inputs = (*verified(), hashes)
    if args.check:
        initialize(*inputs)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'traces').mkdir()
            for i, table in enumerate(arena.TABLES):
                arena.play_match(i, 3799999900 + i, i, root)
                print(table, 'replay OK', flush=True)
        return
    config = dict(candidate='E5', parent='E4', beta=2, update=10, files=hashes, seeds=SEEDS,
                  tables={k: list(v) for k, v in arena.TABLES.items()}, script=e.sha(__file__),
                  arena=e.sha(arena.__file__), base=e.sha(e.pool.BASE), engine=e.ENGINE_VERSION,
                  policy=e.sha(e.ROOT / 'e_policy.py'), features=e.sha(e.ROOT / 'e_gate_features.py'))
    e.prepare(OUT, config)
    for sub in ('blocks', 'traces'):
        (OUT / sub).mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=inputs) as pool:
        futures = [pool.submit(arena.play_seed, (i, seed, OUT)) for i, seed in enumerate(SEEDS)]
        for job in as_completed(futures):
            rows.extend(job.result())
            e.atomic_json(OUT / 'progress.json', dict(games=len(rows), total=512))
            print(f'{len(rows)}/512', flush=True)
    rows.sort(key=lambda row: (row['seed'], row['seat']))
    summary = arena.summary(rows, SEEDS)
    e.atomic_json(OUT / 'report.json', dict(summary=summary, config=config, games=rows))
    print(summary['overall'], summary['candidate_minus_parent'])


if __name__ == '__main__':
    main()
