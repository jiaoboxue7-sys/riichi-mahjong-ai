"""Same-checkpoint E7C margin-input ablation tournament (shared walls, rotated seats).

Compares intact E7C (`candidate`) against the exact same E7C checkpoint with its
`margin = log1p(top1 - top2)` strength input replaced by a fixed constant (`parent`):
  - `--ablation-mode median`: per-repeat empirical median of margin_feat from
    diagnostics/e7_behavior_margin_v1/e7_vs_e5/E7C_r{repeat}.json (isolates
    state-dependent margin modulation without shifting typical input scale).
  - `--ablation-mode zero`: constant 0.0 (removes the margin channel entirely).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json

import torch
from torch import nn

import evaluate_e7 as e7
from e_gate_features import gate_features
from e_policy import CLIP, centered, features

e, arena, old = e7.e, e7.arena, e7.old
PAIR = {'candidate': 'candidate', 'parent': 'parent'}


class MarginAblatedPolicy(nn.Module):
    def __init__(self, inner, margin_value):
        super().__init__()
        self.inner = inner
        self.margin_value = float(margin_value)
        self.scale = inner.scale
        self.beta = inner.beta
        self.eval()

    def prior(self, state):
        return self.inner.prior(state)

    def compute(self, tiles, state, actions, mask, equal=False, prior_only=False):
        if equal or prior_only:
            return self.inner.compute(tiles, state, actions, mask, equal=equal, prior_only=prior_only)
        logits, x = features(self.inner.base, (tiles, state, actions, mask))
        scores = self.inner.predictors(x, actions, mask)
        context = gate_features(state, tiles, x, scores, mask)
        weights = self.inner.mix(state, context, False, False)
        margin = logits.new_zeros((len(state), 1))
        valid = mask.sum(1) >= 2
        if valid.any():
            margin[valid, 0] = self.margin_value
        context = torch.cat((context, margin), dim=1)
        beta = 4.0 * self.inner.strength(context).sigmoid()
        z = (centered(scores, mask) / self.inner.scale).clamp(-CLIP, CLIP)
        mixed = logits + beta * (z * weights[:, None]).sum(-1)
        return mixed.masked_fill(~mask, -torch.inf), weights, scores, logits, beta

    def components(self, *args, **kwargs):
        return self.compute(*args, **kwargs)[:4]


def calibration_value(repeat, mode):
    if mode == 'zero':
        return 0.0, None
    path = e.ROOT / 'diagnostics' / 'e7_behavior_margin_v1' / 'e7_vs_e5' / f'E7C_r{repeat}.json'
    if not path.exists():
        raise FileNotFoundError(
            f'Missing offline calibration file {path}. Run analyze_e7_behavior_and_margin.py first.'
        )
    data = e.load(path)
    return float(data['margin_feat_summary']['median']), dict(
        path=str(path.relative_to(e.ROOT)),
        sha256=e.sha(path),
    )


def models_for(repeat, mode):
    c, ch = e7.load_models(repeat, 'C')
    margin_val, cal_meta = calibration_value(repeat, mode)
    intact = c['candidate']
    ablated = MarginAblatedPolicy(intact, margin_val).eval().requires_grad_(False)
    hashes = {
        'candidate_E7C_intact': ch['candidate'],
        'parent_E7C_margin_ablated': ch['candidate'],
        'ablation_mode': mode,
        'margin_value': margin_val,
        'calibration': cal_meta,
    }
    return {'candidate': intact, 'parent': ablated}, hashes


def init_worker(repeat, mode):
    models, _ = models_for(repeat, mode)
    old.initialize(models)


def seeds_for(repeat, check):
    count = 4 if check else 128
    # Disjoint from all prior evaluation seeds (3100M..3813M and 4000M..4257M)
    base = 3890000000 if check else 3900000000 + (repeat - 1) * 15000000
    return [base + i * 104729 for i in range(count)]


def run(workers, mode, check):
    tag = f'e7c_margin_{mode}_check_v1' if check else f'e7c_margin_{mode}_512_v1'
    root = e.ROOT / 'diagnostics' / tag
    root.mkdir(parents=True, exist_ok=True)
    arena.TABLES = arena.REWARD_AB_TABLES
    with old.lock(root):
        for repeat in ((1,) if check else (1, 2, 3)):
            seeds = seeds_for(repeat, check)
            count = len(seeds)
            folder = root / f'r{repeat}'
            for sub in ('blocks', 'traces'):
                (folder / sub).mkdir(parents=True, exist_ok=True)
            models, hashes = models_for(repeat, mode)
            del models
            manifest = dict(
                models=hashes,
                seeds=seeds,
                tables=arena.REWARD_AB_TABLES,
                comparison=f'E7C intact minus E7C margin-{mode} (same checkpoint); shared wall and rotated seats',
                engine=e.ENGINE_VERSION,
                rules=e.RULE_FLAGS,
                evaluator=e.sha(__file__),
                source=e.sha(e7.__file__),
                trainer=e.sha(e7.adaptive.__file__),
            )
            manifest = json.loads(json.dumps(manifest))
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
            print(f'r{repeat} ({mode}): {len(blocks) * 4}/{count * 4} games', flush=True)
            if pending:
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=init_worker,
                    initargs=(repeat, mode),
                ) as pool:
                    futures = {
                        pool.submit(old.play, folder, PAIR, index, seed): seed
                        for index, seed in pending
                    }
                    for future in as_completed(futures):
                        blocks[futures[future]] = future.result()
                        print(f'r{repeat} ({mode}): {len(blocks) * 4}/{count * 4} games', flush=True)
            rows = [row for seed in seeds for row in blocks[seed]]
            summary = arena.summary(rows, seeds)
            e.atomic_json(folder / 'report.json', dict(manifest=manifest, summary=summary, games=rows))
            print(f'r{repeat} E7C intact minus margin-{mode}: {summary["candidate_minus_parent"]}', flush=True)
        if not check:
            from analyze_e7_behavior_and_margin import pooled_paired_tournament_summary
            pooled = pooled_paired_tournament_summary(root)
            e.atomic_json(root / 'summary.json', pooled)
            print(f'Pooled E7C intact minus margin-{mode}: {pooled["overall_candidate_minus_parent"]}', flush=True)
    print('Margin ablation evaluation complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--ablation-mode', choices=('median', 'zero'), default='median')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    e7.torch.set_num_threads(1)
    run(args.workers, args.ablation_mode, args.check)
