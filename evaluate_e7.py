"""Evaluate nine E7 checkpoints against matched E5 beta=2 across four tables."""
import argparse
from pathlib import Path
import torch
import evaluate_e45_6144 as old
import train_adaptive_beta as adaptive

e, arena = old.e, old.arena
OUT = e.ROOT/'diagnostics/e7_vs_e5_512_v1'


def load_models(repeat, variant):
    assets = adaptive.verified_assets()
    path = adaptive.ROOT/f'E7{variant}_r{repeat}'/'policy_0040.pt'
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = e.load(path.parent/'manifest.json')
    if ck['config'] != cfg or ck['update'] != 40 or cfg['variant'] != variant:
        raise ValueError(f'Invalid checkpoint {path}')
    candidate = adaptive.build(variant, assets).cpu()
    for layer, name in ((candidate.base.actor,'actor'),(candidate.gate,'gate'),
                        (candidate.anchor,'anchor'),(candidate.strength,'strength')):
        layer.load_state_dict(ck[name])
    seed = e.SEEDS[repeat-1]
    parent_path = e.ROOT/'rl_runs'/f'e1b_mixed_beta2_v1_E5_{seed}'/'policy_0040.pt'
    parent_ck = torch.load(parent_path, map_location='cpu', weights_only=True)
    parent_cfg = e.load(parent_path.parent/'manifest.json')
    if parent_ck['config'] != parent_cfg or parent_ck['update'] != 40:
        raise ValueError(f'Invalid checkpoint {parent_path}')
    base, _ = adaptive.baseline.load_public_checkpoint(e.pool.BASE)
    pred = adaptive.baseline.MixedPredictors(base.width, assets[0]['heads'], assets[1]['risk'], assets[1]['offset'])
    parent = adaptive.baseline.E1BPolicy(base, pred, 'E5', scale=assets[2]['scale'], beta=2.)
    for layer, name in ((parent.base.actor,'actor'), (parent.gate,'gate'), (parent.anchor,'anchor')):
        layer.load_state_dict(parent_ck[name])
    models = {'candidate': candidate.eval().requires_grad_(False), 'parent': parent.eval().requires_grad_(False)}
    return models, {'candidate': e.sha(path), 'parent': e.sha(parent_path)}


def run(check):
    root = OUT / ('check' if check else 'formal')
    root.mkdir(parents=True, exist_ok=True)
    with old.lock(root):
        for repeat in (1,2,3):
            for variant in 'ABC':
                if check and (repeat,variant) != (1,'A'):
                    continue
                name = f'E7{variant}_r{repeat}'
                models, hashes = load_models(repeat, variant)
                folder = root/name
                folder.mkdir(exist_ok=True)
                for sub in ('blocks','traces'):
                    (folder/sub).mkdir(exist_ok=True)
                count = 4 if check else 128
                start = 3100000000 + ((repeat-1)*3 + 'ABC'.index(variant))*1000000
                seeds = [start+i*104729 for i in range(count)]
                manifest = dict(models=hashes, seeds=seeds, tables=arena.REWARD_AB_TABLES,
                                comparison='E7 against independently trained E5 beta=2, same table',
                                engine=e.ENGINE_VERSION, rules=e.RULE_FLAGS,
                                script=e.sha(__file__), training_script=e.sha(adaptive.__file__))
                mp = folder/'manifest.json'
                if mp.exists() and e.load(mp) != manifest:
                    raise ValueError('Evaluation manifest mismatch')
                if not mp.exists():
                    e.atomic_json(mp, manifest)
                old.MODELS.clear()
                old.initialize(models)
                rows = []
                for index, seed in enumerate(seeds):
                    cached = old.cached(folder, seed)
                    if not cached:
                        cached = old.play(folder, {'candidate':'candidate','parent':'parent'}, index, seed)
                    rows.extend(cached)
                    print(name, len(rows), '/', count*4, flush=True)
                summary = arena.summary(rows, seeds)
                e.atomic_json(folder/'report.json', dict(manifest=manifest, summary=summary, games=rows))
                print(name, summary['candidate_minus_parent'], flush=True)
    print('E7 evaluation completed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.check)
