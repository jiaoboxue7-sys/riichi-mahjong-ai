"""Adaptive-strength ablations for the E1-B study. Run --check or --full."""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import train_e1b_gate_beta2 as baseline
from e_gate_features import gate_features, gate_size
from e_policy import CLIP, centered, features, fuse
from evaluate_e45_6144 import lock

e = baseline.e
ROOT = e.ROOT / 'rl_runs' / 'adaptive_beta_v1'


class AdaptivePolicy(baseline.E1BPolicy):
    def __init__(self, base, predictors, variant, scale):
        super().__init__(base, predictors, 'E4' if variant == 'A' else 'E5', scale=scale, beta=2.)
        self.variant = variant
        width = gate_size(base.width) + int(variant == 'C')
        self.strength = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.strength[-1].weight)
        nn.init.zeros_(self.strength[-1].bias)
        self.eval()

    def compute(self, tiles, state, actions, mask, equal=False, prior_only=False):
        logits, x = features(self.base, (tiles, state, actions, mask))
        scores = self.predictors(x, actions, mask)
        context = gate_features(state, tiles, x, scores, mask)
        weights = self.mix(state, context, equal, prior_only)
        if equal or prior_only:
            fixed = fuse(logits, scores, mask, weights, self.scale, self.beta)
            return fixed, weights, scores, logits, logits.new_full((len(state), 1), self.beta)
        if self.variant == 'C':
            fixed = fuse(logits, scores, mask, self.prior(state), self.scale, self.beta)
            margin = logits.new_zeros((len(state), 1))
            valid = mask.sum(1) >= 2
            if valid.any():
                top = fixed.detach()[valid].topk(2).values
                margin[valid, 0] = torch.log1p(top[:, 0] - top[:, 1])
            context = torch.cat((context, margin), dim=1)
        beta = 4 * self.strength(context).sigmoid()
        z = (centered(scores, mask) / self.scale).clamp(-CLIP, CLIP)
        mixed = logits + beta * (z * weights[:, None]).sum(-1)
        return mixed.masked_fill(~mask, -torch.inf), weights, scores, logits, beta

    def components(self, *args, **kwargs):
        return self.compute(*args, **kwargs)[:4]


def build(variant, assets):
    heads, risk, cal = assets
    base, _ = baseline.load_public_checkpoint(e.pool.BASE)
    pred = baseline.MixedPredictors(base.width, heads['heads'], risk['risk'], risk['offset'])
    return AdaptivePolicy(base, pred, variant, cal['scale']).to(e.DEVICE)


def opponents():
    agents = {k:e.PublicContextAgent(e.FILES[k]) for k in ('baseline_v6','historical_v6','parent')}
    agents.update(v5=e.pool.FullPolicyAgent(checkpoint=e.pool.V5), phoenix=e.pool.PhoenixDiscard(),
                  kobalab=e.pool.NodeOpponent('kobalab'), manue=e.pool.NodeOpponent('manue'))
    return agents


def train(out, cfg, assets, agents, predictor):
    e.prepare(out, cfg)
    (out/'traces').mkdir(exist_ok=True)
    seed, variant = cfg['seed'], cfg['variant']
    torch.manual_seed(seed)
    model = build(variant, assets)
    adaptive = [p for layer in (model.strength, model.gate) for p in layer.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([dict(params=model.base.actor.parameters(), lr=cfg['actor_lr']),
                             dict(params=adaptive, lr=cfg['gate_lr'])], weight_decay=0.)
    history = []
    for step in range(1, cfg['updates']+1):
        path = out/f'policy_{step:04d}.pt'
        if not path.exists():
            break
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['config'] != cfg or saved['update'] != step:
            raise ValueError(f'Incompatible checkpoint {path}')
        history.append(saved['summary'])
    if history:
        for key in ('gate','anchor','strength'):
            getattr(model,key).load_state_dict(saved[key])
        model.base.actor.load_state_dict(saved['actor'])
        opt.load_state_dict(saved['optimizer'])
        e.atomic_json(out/'history.json', history)
    print(f"{out.name} resume {len(history)}/{cfg['updates']}", flush=True)
    size = cfg['games_per_update']
    for u in range(len(history), cfg['updates']):
        batch, games = [], []
        for i in range(u*size, (u+1)*size):
            game_seed = seed+i
            torch.manual_seed(game_seed)
            random.seed(game_seed)
            table, seat, names = e.pool.opponent_table(i, game_seed)
            trace = out/'traces'/f'game_{i:06d}.json'
            traj, result, reward, _ = e.rollout(model, e.DEVICE, game_seed, seat, names, agents, trace, predictor)
            if not traj:
                raise ValueError('Empty rollout')
            batch.append((traj, reward))
            games.append(dict(seed=game_seed, seat=seat, table=table, rank=result['ranks'][seat],
                              score=result['scores'][seat], wins=result['wins'][seat],
                              deal_ins=result['deal_in_rounds'][seat], rounds=result['rounds']))
            print(f"{out.name} game {i+1}/{size*cfg['updates']} rank={games[-1]['rank']}", flush=True)
        for attempt in range(5):
            metrics = e.guarded_update(model, opt, batch, e.DEVICE, cfg['batch_size'], cfg['epochs'],
                                       np.random.default_rng([seed,u]), cfg['target_kl'])
            if not metrics['rejected']:
                break
            for group in opt.param_groups:
                group['lr'] *= .5
        else:
            raise RuntimeError('KL limit exceeded after five attempts, checkpoint retained')
        states = [s for traj, _ in batch for s, _, _ in traj]
        strengths = []
        with torch.no_grad():
            for start in range(0,len(states),64):
                tensors = [t.to(e.DEVICE) for t in e.collate_public(states[start:start+64])]
                strengths.append(model.compute(*tensors)[-1].cpu())
        beta = torch.cat(strengths)
        rounds = sum(g['rounds'] for g in games)
        metrics.update(beta_mean=beta.mean().item(), beta_std=beta.std(unbiased=False).item(),
                       kl_retries=attempt, learning_rates=[g['lr'] for g in opt.param_groups],
                       mean_rank=sum(g['rank'] for g in games)/size, score=sum(g['score'] for g in games)/size,
                       win_rate=sum(g['wins'] for g in games)/rounds,
                       deal_in_rate=sum(g['deal_ins'] for g in games)/rounds)
        summary = dict(update=u+1, games=games, metrics=metrics)
        json.dumps(summary, allow_nan=False)
        e.save(out/f'policy_{u+1:04d}.pt', dict(config=cfg, update=u+1, summary=summary,
               actor=model.base.actor.state_dict(), gate=model.gate.state_dict(), anchor=model.anchor.state_dict(),
               strength=model.strength.state_dict(), optimizer=opt.state_dict()))
        history.append(summary)
        e.atomic_json(out/'history.json', history)
        print(f'{out.name} update {u+1} {metrics}', flush=True)


def verified_assets():
    # Windows checkouts may convert the original LF Python sources to CRLF.
    expected = e.load(e.E1/'manifest.json')['code']
    expected['e1b_policy.py'] = e.load(baseline.CAL)['policy']
    raw_hash = e.sha

    def source_hash(path):
        path = Path(path)
        digest = raw_hash(path)
        if path.suffix == '.py' and path.name in expected and digest != expected[path.name]:
            normalized = path.read_bytes().replace(b'\r\n', b'\n')
            if hashlib.sha256(normalized).hexdigest() == expected[path.name]:
                return expected[path.name]
            # The archived adapter has an LF body and a CRLF suffix.
            if path.name == 'e1b_policy.py':
                lines = normalized.splitlines(keepends=True)
                for split in range(len(lines)):
                    original = b''.join(lines[:split]) + b''.join(lines[split:]).replace(b'\n', b'\r\n')
                    if hashlib.sha256(original).hexdigest() == expected[path.name]:
                        return expected[path.name]
        return digest

    with patch.object(e, 'sha', source_hash):
        return baseline.verified()


def run(root, check):
    assets = verified_assets()
    agents, predictor = opponents(), e.pool.load_predictor()
    for repeat, seed in enumerate(e.SEEDS[:1 if check else 3], 1):
        for variant in 'ABC':
            cfg = e.settings('E4' if variant=='A' else 'E5', seed)
            cfg.update(variant=variant, beta=2., beta_max=4., scale=assets[2]['scale'],
                       calibration=e.sha(baseline.CAL), e1b=e.sha(baseline.E1B/'best.pt'),
                       script=e.sha(__file__), trainer=e.sha(e.__file__), check=check)
            if check:
                cfg.update(updates=1, games_per_update=2)
            out = root/f'E7{variant}_r{repeat}'
            train(out, cfg, assets, agents, predictor)
            if check:
                train(out, cfg, assets, agents, predictor)
    print('CHECK PASSED' if check else 'TRAINING COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--full', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available() or not shutil.which('node'):
        raise RuntimeError('CUDA and Node.js required')
    if args.check:
        with TemporaryDirectory() as tmp:
            run(Path(tmp), True)
    else:
        with lock(ROOT):
            run(ROOT, False)
