"""Branch the round-reward PPO run with a seat-balanced pool of opponents."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from env_adapter import ENGINE_VERSION, RULE_FLAGS
from full_policy import FullPolicyAgent
from match_agents import BaselineAgent
from train_v6_round_reward import POOL, RANK_MODEL, ROOT, load_predictor
from external_opponents import NodeOpponent, PhoenixDiscard
from expanded_rollout import rollout
from train_v6_value_stage4 import atomic_json, restore_state, save_state, sha
from v6_public_policy import PublicContextAgent, load_public_checkpoint, save_public_checkpoint
from v6_round_reward_update import value_update
from v6_value_update import PublicValue, value_update as terminal_value_update


PARENT = ROOT / 'rl_runs/v6_external_pool640_seed2300000000'
BASE = PARENT / 'update_0040.pth'
V5 = ROOT / 'tenhou_imitation_v5/best.pth'
TRAIN_TABLES = {
    'new_opponents': ('kobalab', 'manue', 'phoenix'),
    'mixed_v6': ('mortal', 'baseline_v6', 'historical_v6'),
    'external_mixed': ('mortal', 'kobalab', 'parent'),
    'mixed_styles': ('v5', 'phoenix', 'manue'),
}


def opponent_table(index, seed):
    # Each update covers every (lineup, learner seat) once. Vary relative seats.
    name = list(TRAIN_TABLES)[index % 16 // 4]
    seat = index % 4
    order = np.random.default_rng(seed).permutation(3)
    opponents = {((seat + offset) % 4): TRAIN_TABLES[name][i]
                 for offset, i in enumerate(order, start=1)}
    return name, seat, opponents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--updates', type=int, default=10)
    parser.add_argument('--seed-base', required=True, type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--advantage', choices=('mixed', 'terminal', 'adaptive'), default='mixed',
                        help='Use fixed, terminal-only, or validation-weighted actor targets')
    parser.add_argument('--hours', type=float, default=10.0)
    args = parser.parse_args()
    if args.hours <= 0:
        parser.error('Hours must be positive')
    deadline = time.monotonic() + args.hours * 3600
    if args.updates < 1 or not 0 <= args.seed_base <= 2**32 - 16 * args.updates:
        parser.error('Invalid update count or seed range')

    torch.set_num_threads(1)
    previous = json.loads((PARENT / 'manifest.json').read_text(encoding='utf8'))
    for filename, digest in previous['code_sha256'].items():
        if sha(ROOT / filename) != digest:
            raise ValueError(f'Parent training source changed: {filename}')
    device = previous['device']
    if previous['engine'] != ENGINE_VERSION or previous['rule_flags'] != RULE_FLAGS:
        raise ValueError('Engine or rules differ from the parent')
    settings = previous['settings']
    pool_files = {**POOL, 'parent': BASE, 'v5': V5}
    pool_hashes = {name: sha(path) for name, path in pool_files.items()}
    if (sha(RANK_MODEL) != previous['rank_predictor_sha256']
            or any(pool_hashes[k] != v for k, v in previous['pool_sha256'].items() if k != 'parent')):
        raise ValueError('Parent pool or rank predictor changed')
    parent_state = PARENT / 'latest_state.pt'
    sources = {**previous['code_sha256'], Path(__file__).name: sha(__file__),
               'match_agents.py': sha(ROOT / 'match_agents.py')}
    for source in ('external_opponents.js', 'external_opponents.py', 'expanded_rollout.py'):
        sources[source] = sha(ROOT / source)
    for folder in ('manue', 'kobalab', 'phoenix_discard'):
        for path in sorted((ROOT / 'external_models' / folder).rglob('*')):
            if path.is_file() and '.git' not in path.parts:
                sources[str(path.relative_to(ROOT))] = sha(path)
    manifest = dict(previous, mode='external_pool', updates=args.updates, games_per_update=16,
                    game_seed_base=args.seed_base, device=device, parent_state_sha256=sha(parent_state),
                    start_sha256=pool_hashes['parent'], pool_sha256=pool_hashes, code_sha256=sources,
                    schedule={name: list(table) for name, table in TRAIN_TABLES.items()},
                    numpy_version=np.__version__, torch_version=str(torch.__version__))
    if args.advantage == 'terminal':
        manifest['settings'] = dict(settings, advantage='terminal minus pre-update value')
        sources['v6_value_update.py'] = sha(ROOT / 'v6_value_update.py')
    model, meta = load_public_checkpoint(BASE)
    if meta.get('training_manifest') != previous or meta.get('rl_update') != previous['updates']:
        raise ValueError('Parent actor checkpoint does not match its run')
    model.to(device).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=0.)
    critic = PublicValue().to(device)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=settings['value_lr'], weight_decay=0.)
    rng = np.random.default_rng()
    state_args = (model, optimizer, critic, critic_optimizer, rng)
    rank_model = load_predictor()
    if args.advantage == 'adaptive':
        from adaptive_round_reward import calibrate, mixed_updater_inputs
        calibration = calibrate(rank_model)
        manifest['calibration'] = calibration
        manifest['actor_target'] = 'terminal + wind-specific weight * (next boundary - terminal)'
        manifest['settings'] = dict(settings, advantage='adaptive actor target minus pre-update value')
        sources['adaptive_round_reward.py'] = sha(ROOT / 'adaptive_round_reward.py')
        print('Calibration:', calibration, flush=True)
    frozen = {name: PublicContextAgent(pool_files[name]) for name in ('baseline_v6', 'historical_v6', 'parent')}
    frozen.update(v5=FullPolicyAgent(checkpoint=V5), phoenix=PhoenixDiscard(),
                  kobalab=NodeOpponent('kobalab'), manue=NodeOpponent('manue'))

    state_path = args.output / 'latest_state.pt'
    history_path = args.output / 'history.json'
    if args.resume:
        # Resume the original adapter only across this specific stale-riichi fix.
        # All other sources, settings, opponents and runtime fields must match.
        original_sources = dict(sources)
        original_sources.update({
            'external_opponents.js': '42ee3c716d167cff3210e81b68c47a7e3056ccb52d05c38841ce95eb11a7e3eb',
            Path(__file__).name: '148b66d8e0be191cd89ec031d1c9ff9b4b3be69b31ea640123ba86a27f19fe7f',
        })
        original_manifest = dict(manifest, code_sha256=original_sources)
        saved_manifest = torch.load(state_path, map_location='cpu', weights_only=True)['manifest']
        # Accept the original timed trainer for its unchanged mixed objective only.
        old_timed_sources = dict(sources)
        old_timed_sources[Path(__file__).name] = '28bfd11bd923fee6d4781d22a6ae2337e9874b68f340f8b38329a9b1cfd8c2b6'
        previous_trainer_sources = dict(sources)
        previous_trainer_sources[Path(__file__).name] = '7ea438ba261df22de99d688aaca6b3d87aca610569d3c90863a12989cf69f52e'
        compatible = (args.advantage == 'mixed' and saved_manifest == dict(manifest, code_sha256=old_timed_sources))
        if compatible or (args.advantage in ('mixed', 'terminal') and
                          saved_manifest == dict(manifest, code_sha256=previous_trainer_sources)):
            history = restore_state(state_path, *state_args, saved_manifest, device)
            save_state(state_path, *state_args, history, manifest)
        elif saved_manifest == original_manifest:
            history = restore_state(state_path, *state_args, original_manifest, device)
            atomic_json(args.output / 'adapter_revision.json', dict(
                completed_updates=len(history), previous=original_sources['external_opponents.js'],
                current=sources['external_opponents.js']))
            save_state(state_path, *state_args, history, manifest)
        else:
            history = restore_state(state_path, *state_args, manifest, device)
        atomic_json(args.output / 'manifest.json', manifest)
        atomic_json(history_path, history)
    else:
        parent_history = restore_state(parent_state, *state_args, previous, device)
        if len(parent_history) != previous['updates'] or any(u['metrics']['rejected'] for u in parent_history):
            raise ValueError('Parent run incomplete or rejected')
        if any(not torch.equal(w.cpu(), frozen['parent'].model.state_dict()[k])
               for k, w in model.state_dict().items()):
            raise ValueError('Parent training state and public actor differ')
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'traces').mkdir()
        history = []
        atomic_json(args.output / 'manifest.json', manifest)
        save_state(state_path, *state_args, history, manifest)

    if history and history[-1]['metrics']['rejected']:
        raise RuntimeError('Last update was rejected')
    for update in range(len(history), args.updates):
        if time.monotonic() >= deadline:
            print('Time budget reached at saved update boundary', flush=True)
            break
        trajectories, games = [], []
        for i in range(16):
            index = update * 16 + i
            seed = args.seed_base + index
            table, seat, opponents = opponent_table(index, seed)
            trace = args.output / 'traces' / f'game_{index:06d}.json'
            traj, result, reward, ends = rollout(model, device, seed, seat, opponents, frozen, trace, rank_model)
            if args.advantage == 'adaptive':
                ends = mixed_updater_inputs(traj, reward, ends, calibration['prediction_weight'])
            trajectories.append((traj, reward, ends))
            games.append(dict(seed=seed, seat=seat, rank=result['ranks'][seat], score=result['scores'][seat],
                              reward=reward, decisions=len(traj), opponents=opponents, table=table,
                              trace=trace.name, replay_verified=True))
            print(f"Game {index + 1}/{16 * args.updates} {table} rank={games[-1]['rank']}", flush=True)
        update_policy = value_update
        if args.advantage == 'terminal':
            trajectories = [(traj, final_reward) for traj, final_reward, _ in trajectories]
            update_policy = terminal_value_update
        metrics = update_policy(model, optimizer, critic, critic_optimizer, trajectories,
                               device, settings['batch_size'], rng, settings['target_kl'])
        history.append(dict(update=update + 1, games=games, metrics=metrics))
        save_public_checkpoint(model, args.output / f'update_{update + 1:04d}.pth',
                               rl_update=update + 1, training_manifest=manifest)
        save_state(state_path, *state_args, history, manifest)
        atomic_json(history_path, history)
        print(f'Update {update + 1}: {metrics}', flush=True)
        if metrics['rejected']:
            raise RuntimeError('Update rolled back at KL guard')


if __name__ == '__main__':
    main()
