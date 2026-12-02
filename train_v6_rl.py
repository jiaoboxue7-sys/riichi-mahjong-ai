"""Experimental on-policy PPO from frozen V6 against three fixed Mortal bots.

No training occurs on import. Rollouts are complete half-games; one seat learns.
The sole reward is terminal rank. Dropout remains disabled during rollout/update.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.distributions import Categorical

from env_adapter import MatchAdapter
from mortal_bridge import MortalBridge
from play_match import match_result
from v6_policy import forward_policy
from v6_public_context import encode_public
from v6_public_policy import collate_public, load_public_checkpoint, save_public_checkpoint

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / 'v6_20261030/frozen_public_5000_20261102/reference_epoch17.pth'
MORTAL = ROOT / 'external_models/mortal/mortal.pth'
RANK_REWARD = (1.0, 1.0 / 3, -1.0 / 3, -1.0)


def inputs(items, device):
    return tuple(t.to(device) for t in collate_public(items))


def dist_for(model, items, device):
    tensors = inputs(items, device)
    _, logits, _ = forward_policy(model, tensors)
    return Categorical(logits=logits.masked_fill(~tensors[3], -torch.inf))


def rollout(model, device, seed, seat):
    game = MatchAdapter(seed)
    opponents = {p: MortalBridge(p) for p in range(4) if p != seat}
    trajectory = []
    while not game.env.done():
        if game.steps >= 20000:
            raise RuntimeError('Incomplete game: step limit')
        views = game.views()
        choices = {}
        for pid, view in views.items():
            if pid != seat:
                choices[pid] = opponents[pid].choose(view, game.env.mjai_log)
                continue
            encoded = encode_public(view)
            if len(encoded.indices) == 1:
                selected = 0
            else:
                with torch.inference_mode():
                    distribution = dist_for(model, [encoded], device)
                    action = distribution.sample()
                    selected = int(action.item())
                    old_logp = float(distribution.log_prob(action).item())
                trajectory.append((encoded, selected, old_logp))
            choices[pid] = encoded.indices[selected]
        game.step(choices)
    result = match_result(game)
    return trajectory, result, RANK_REWARD[result['ranks'][seat] - 1]


def ppo_objective(new_logp, old_logp, advantage, entropy, weights=None, clip=0.1, entropy_weight=0.001):
    ratio = (new_logp - old_logp).exp()
    weights = torch.ones_like(ratio) if weights is None else weights
    policy = -(weights * torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)).mean()
    return policy - entropy_weight * entropy.mean(), ((ratio - 1) - (new_logp - old_logp)).mean()


def update(model, optimizer, trajectories, device, batch_size, epochs, rng, target_kl):
    rewards = np.array([t[1] for t in trajectories], dtype=np.float64)
    # Per-game centering avoids overweighting games with longer trajectories.
    centered = rewards - rewards.mean()
    records = [(x, a, lp, float(centered[g]), 1.0 / len(traj))
               for g, (traj, _) in enumerate(trajectories) if traj for x, a, lp in traj]
    if not records:
        raise RuntimeError('No nontrivial decisions collected')
    scale = max(float(np.std(rewards)), 1e-6)
    losses, kls = [], []
    # Game weights adjust for length, normalized for stable gradient size.
    weights = np.array([r[4] for r in records]); weights /= weights.mean()
    for epoch in range(epochs):
        order = rng.permutation(len(records))
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            batch = [records[i] for i in ids]
            distribution = dist_for(model, [r[0] for r in batch], device)
            action = torch.tensor([r[1] for r in batch], device=device)
            old = torch.tensor([r[2] for r in batch], device=device)
            adv = torch.tensor([r[3] / scale for r in batch], dtype=torch.float32, device=device)
            w = torch.tensor(weights[ids], dtype=torch.float32, device=device)
            new = distribution.log_prob(action)
            loss, kl = ppo_objective(new, old, adv, distribution.entropy(), w)
            if not torch.isfinite(loss) or not torch.isfinite(kl):
                raise RuntimeError('Nonfinite PPO loss or KL')
            if float(kl.detach()) > target_kl:
                return {'loss_mean': float(np.mean(losses)) if losses else None, 'max_sample_kl': float(kl.detach()), 'early_stop': True, 'decisions': len(records)}
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach())); kls.append(float(kl.detach()))
    return {'loss_mean': float(np.mean(losses)), 'max_sample_kl': max(kls), 'early_stop': False, 'decisions': len(records)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT)
    p.add_argument('--updates', type=int, default=10)
    p.add_argument('--games-per-update', type=int, default=4)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--target-kl', type=float, default=.02)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--seed', type=int, default=20261128)
    p.add_argument('--game-seed-base', type=int, default=900000000,
                   help='First environment seed; choose a non-overlapping range for a new run')
    a = p.parse_args()
    if (a.updates < 1 or a.games_per_update < 2 or a.epochs < 1 or a.batch_size < 1
            or a.lr <= 0 or a.target_kl <= 0 or a.game_seed_base < 0
            or a.game_seed_base + a.updates * a.games_per_update - 1 > 2**32 - 1):
        p.error('Invalid training settings')
    if a.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; explicitly use --device cpu')
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); torch.manual_seed(a.seed); random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model, _ = load_public_checkpoint(a.checkpoint)
    model.to(a.device).eval()  # deterministic behavior with gradients during update
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.)
    manifest = dict(algorithm='PPO-clip terminal-rank, game-weighted', device=a.device, seed=a.seed,
        start_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        opponent_sha256=hashlib.sha256(MORTAL.read_bytes()).hexdigest(),
        reward=list(RANK_REWARD), games_per_update=a.games_per_update, updates=a.updates,
        epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, target_kl=a.target_kl,
        game_seed_base=a.game_seed_base,
        seed_rule='game_seed_base + update * games_per_update + game', dropout='disabled',
        opponents='three independent fixed bundled Mortal bots',
        limitation='experimental small-batch Monte Carlo PPO; no value network; not resumable')
    (a.output / 'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    history = []
    for u in range(a.updates):
        trajectories, results = [], []
        for g in range(a.games_per_update):
            n = u*a.games_per_update+g; seat = n % 4; seed = a.game_seed_base+n
            trajectory, result, reward = rollout(model, a.device, seed, seat)
            trajectories.append((trajectory, reward))
            results.append(dict(seed=seed,seat=seat,rank=result['ranks'][seat],score=result['scores'][seat],reward=reward, decisions=len(trajectory)))
            print(f"update={u+1}/{a.updates} game={g+1}/{a.games_per_update} rank={results[-1]['rank']} score={results[-1]['score']} decisions={len(trajectory)}",flush=True)
        metrics = update(model, optimizer, trajectories, a.device, a.batch_size, a.epochs, rng, a.target_kl)
        history.append(dict(update=u+1, games=results, metrics=metrics))
        save_public_checkpoint(model, a.output / f'update_{u+1:04d}.pth', rl_update=u+1, training_manifest=manifest)
        (a.output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        print(f"update={u+1} mean_rank={np.mean([x['rank'] for x in results]):.3f} metrics={metrics}",flush=True)


if __name__ == '__main__':
    main()
