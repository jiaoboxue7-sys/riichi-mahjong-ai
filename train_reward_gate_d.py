"""Experimental D: meta-learn a public-state reward mixture in guarded PPO.

Runs independently from the A/B/C study. Resume only at complete update
boundaries. The gate's outer objective is an action-level surrogate, not an
unbiased estimate of the complete-game gradient.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from env_adapter import ENGINE_VERSION, RULE_FLAGS
from expanded_rollout import rollout
from external_opponents import NodeOpponent, PhoenixDiscard
from full_policy import FullPolicyAgent
from reward_gate_meta import RewardGate, meta_gate_step
from train_v6_external_timed import BASE, PARENT, TRAIN_TABLES, V5, opponent_table
from train_v6_round_reward import POOL, RANK_MODEL, ROOT, load_predictor
from train_v6_value_stage4 import atomic_json, restore_state, sha
from v6_public_context import GLOBAL_SIZE
from v6_public_policy import PublicContextAgent, load_public_checkpoint, save_public_checkpoint
from v6_round_reward_update import value_update
from v6_value_update import PublicValue


def adapt_targets(gate, trajectories, device, batch_size=256):
    """Encode a variable mixture for the existing 50/50 PPO updater."""
    result, alphas = [], []
    with torch.no_grad():
        for traj, terminal, ends in trajectories:
            if not traj or len(traj) != len(ends):
                raise ValueError('Invalid trajectory')
            weights = []
            for start in range(0, len(traj), batch_size):
                features = np.stack([row[0].global_state for row in traj[start:start + batch_size]])
                weights.extend(gate(torch.as_tensor(features, dtype=torch.float32, device=device)).cpu().tolist())
            # Updater computes .5 * (terminal + supplied_end) - baseline.
            adjusted = [terminal + 2 * a * (end - terminal) for a, end in zip(weights, ends, strict=True)]
            result.append((traj, terminal, adjusted))
            alphas.extend(weights)
    return result, np.asarray(alphas)


def save_state(path, model, optimizer, critic, critic_optimizer, gate, gate_optimizer, rng, history, manifest):
    state = dict(version=1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 critic=critic.state_dict(), critic_optimizer=critic_optimizer.state_dict(),
                 gate=gate.state_dict(), gate_optimizer=gate_optimizer.state_dict(),
                 numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 python_rng=random.getstate(), history=history, manifest=manifest)
    temporary = Path(str(path) + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_state(path, model, optimizer, critic, critic_optimizer, gate, gate_optimizer, rng, manifest):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['version'] != 1 or state['manifest'] != manifest:
        raise ValueError('Resume settings, source hashes, or runtime do not match')
    for obj, key in ((model, 'model'), (optimizer, 'optimizer'), (critic, 'critic'),
                     (critic_optimizer, 'critic_optimizer'), (gate, 'gate'), (gate_optimizer, 'gate_optimizer')):
        obj.load_state_dict(state[key])
    rng.bit_generator.state = state['numpy_rng']
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        if not torch.cuda.is_available() or len(state['cuda_rng']) != torch.cuda.device_count():
            raise ValueError('CUDA availability or device count differs')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    random.setstate(state['python_rng'])
    return state['history']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seed-base', required=True, type=int)
    p.add_argument('--updates', type=int, default=40)
    p.add_argument('--hours', type=float, default=10)
    p.add_argument('--gate-lr', type=float, default=0.001)
    p.add_argument('--meta-inner-lr', type=float, default=0.0003)
    p.add_argument('--meta-samples', type=int, default=8)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if (a.updates < 1 or a.hours <= 0 or a.gate_lr <= 0 or a.meta_inner_lr <= 0
            or a.meta_samples < 1 or a.seed_base < 0 or a.seed_base + 16*a.updates > 2**32):
        p.error('Invalid training parameters')
    deadline = time.monotonic() + a.hours * 3600
    torch.set_num_threads(1)
    previous = json.loads((PARENT / 'manifest.json').read_text(encoding='utf8'))
    for name, digest in previous['code_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'Parent training source changed: {name}')
    if previous['engine'] != ENGINE_VERSION or previous['rule_flags'] != RULE_FLAGS:
        raise ValueError('Engine or rules differ from parent')
    device, settings = previous['device'], previous['settings']
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Parent used CUDA but CUDA is unavailable')
    torch.manual_seed(a.seed_base)
    random.seed(a.seed_base)
    pool_files = {**POOL, 'parent': BASE, 'v5': V5}
    pool_hashes = {name: sha(path) for name, path in pool_files.items()}
    if sha(RANK_MODEL) != previous['rank_predictor_sha256'] or any(
            pool_hashes[k] != v for k, v in previous['pool_sha256'].items() if k != 'parent'):
        raise ValueError('Parent pool or rank predictor changed')
    sources = dict(previous['code_sha256'])
    for name in ('train_reward_gate_d.py', 'reward_gate_meta.py', 'train_v6_external_timed.py',
                 'external_opponents.js', 'external_opponents.py', 'expanded_rollout.py', 'match_agents.py'):
        sources[name] = sha(ROOT / name)
    for folder in ('manue', 'kobalab', 'phoenix_discard'):
        for path in sorted((ROOT / 'external_models' / folder).rglob('*')):
            if path.is_file() and '.git' not in path.parts:
                sources[str(path.relative_to(ROOT))] = sha(path)
    manifest = dict(algorithm='D_meta_gate', version=1, parent_state_sha256=sha(PARENT/'latest_state.pt'),
        start_sha256=sha(BASE), pool_sha256=pool_hashes, rank_predictor_sha256=sha(RANK_MODEL),
        code_sha256=sources, engine=ENGINE_VERSION, rule_flags=RULE_FLAGS, device=device,
        numpy_version=np.__version__, torch_version=str(torch.__version__), settings=settings,
        updates=a.updates, games_per_update=16, game_seed_base=a.seed_base,
        schedule={name: list(table) for name, table in TRAIN_TABLES.items()},
        gate=dict(input='46 public global features', low=.05, high=.95, learning_rate=a.gate_lr,
                  meta_inner_lr=a.meta_inner_lr, samples_per_game=a.meta_samples,
                  inner_outer='random disjoint games within each rollout',
                  limitation='one-step actor-only SGD surrogate; action-level importance ratio; experimental'))
    model, meta = load_public_checkpoint(BASE)
    if meta.get('training_manifest') != previous or meta.get('rl_update') != previous['updates']:
        raise ValueError('Parent actor checkpoint does not match its run')
    model.to(device).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=0.)
    critic = PublicValue().to(device)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=settings['value_lr'], weight_decay=0.)
    gate = RewardGate(GLOBAL_SIZE).to(device)
    gate_optimizer = torch.optim.Adam(gate.parameters(), lr=a.gate_lr)
    rng = np.random.default_rng()
    state_path = a.output / 'latest_state.pt'
    if a.resume:
        history = load_state(state_path, model, optimizer, critic, critic_optimizer, gate, gate_optimizer, rng, manifest)
        atomic_json(a.output/'history.json', history)
        if history and history[-1]['metrics']['rejected']:
            raise RuntimeError('Previous update rejected; investigate before resuming')
    else:
        if a.output.exists():
            raise FileExistsError(f'Output already exists: {a.output}')
        prior = restore_state(PARENT/'latest_state.pt', model, optimizer, critic, critic_optimizer, rng, previous, device)
        if len(prior) != previous['updates'] or any(item['metrics']['rejected'] for item in prior):
            raise ValueError('Parent run incomplete or rejected')
        reference, _ = load_public_checkpoint(BASE)
        if any(not torch.equal(w.cpu(), reference.state_dict()[k]) for k, w in model.state_dict().items()):
            raise ValueError('Parent actor and state differ')
        # Match the other study arms: start from the same actor/critic/optimizer,
        # while using an independent reproducible stream for gate and rollouts.
        torch.manual_seed(a.seed_base); random.seed(a.seed_base); rng = np.random.default_rng(a.seed_base)
        a.output.mkdir(parents=True)
        (a.output/'traces').mkdir()
        history = []
        atomic_json(a.output/'manifest.json', manifest)
        save_state(state_path, model, optimizer, critic, critic_optimizer, gate, gate_optimizer, rng, history, manifest)
    rank_model = load_predictor()
    frozen = {name: PublicContextAgent(pool_files[name]) for name in ('baseline_v6','historical_v6','parent')}
    frozen.update(v5=FullPolicyAgent(checkpoint=V5), phoenix=PhoenixDiscard(),
                  kobalab=NodeOpponent('kobalab'), manue=NodeOpponent('manue'))
    for update in range(len(history), a.updates):
        if time.monotonic() >= deadline:
            print('Time budget reached at saved update boundary', flush=True)
            break
        trajectories, games = [], []
        for i in range(16):
            index = update*16+i
            seed = a.seed_base+index
            table, seat, opponents = opponent_table(index, seed)
            trace = a.output/'traces'/f'game_{index:06d}.json'
            traj, result, reward, ends = rollout(model, device, seed, seat, opponents, frozen, trace, rank_model)
            trajectories.append((traj, reward, ends))
            games.append(dict(seed=seed, seat=seat, rank=result['ranks'][seat], score=result['scores'][seat],
                              reward=reward, decisions=len(traj), opponents=opponents, table=table,
                              trace=trace.name, replay_verified=True))
            print(f"Game {index+1}/{16*a.updates} rank={games[-1]['rank']} score={games[-1]['score']}", flush=True)
        gate_before, gate_opt_before = copy.deepcopy(gate.state_dict()), copy.deepcopy(gate_optimizer.state_dict())
        # Math attention supports higher-order derivatives on CUDA.
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            meta_metrics = meta_gate_step(model, critic, gate, gate_optimizer, trajectories, device, rng,
                                         inner_lr=a.meta_inner_lr, sample_per_game=a.meta_samples)
        targets, alphas = adapt_targets(gate, trajectories, device)
        metrics = value_update(model, optimizer, critic, critic_optimizer, targets, device,
                               settings['batch_size'], rng, settings['target_kl'])
        if metrics['rejected']:
            gate.load_state_dict(gate_before); gate_optimizer.load_state_dict(gate_opt_before)
        metrics.update(gate_meta=meta_metrics, alpha_mean=float(alphas.mean()),
                       alpha_min=float(alphas.min()), alpha_max=float(alphas.max()))
        history.append(dict(update=update+1, games=games, metrics=metrics))
        temp = a.output/f'update_{update+1:04d}.pth.tmp'
        save_public_checkpoint(model, temp, rl_update=update+1, training_manifest=manifest)
        os.replace(temp, a.output/f'update_{update+1:04d}.pth')
        gate_path = a.output/f'gate_{update+1:04d}.pt'
        gate_temp = Path(str(gate_path) + '.tmp')
        torch.save(dict(update=update+1, gate=gate.state_dict(), optimizer=gate_optimizer.state_dict(),
                        metrics=metrics['gate_meta']), gate_temp)
        os.replace(gate_temp, gate_path)
        save_state(state_path, model, optimizer, critic, critic_optimizer, gate, gate_optimizer, rng, history, manifest)
        atomic_json(a.output/'history.json', history)
        print(f"Update {update+1}/{a.updates} rank={np.mean([g['rank'] for g in games]):.3f} "
              f"score={np.mean([g['score'] for g in games]):.0f} alpha={metrics['alpha_mean']:.4f} "
              f"gate_grad={meta_metrics['gate_grad_norm']:.6g} KL={metrics['whole_rollout_kl']:.6g}", flush=True)
        if metrics['rejected']:
            raise RuntimeError('KL guard rejected update; gate and actor restored')


if __name__ == '__main__':
    main()
