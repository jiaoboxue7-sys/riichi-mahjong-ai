"""Matched fixed-alpha control for the frozen D run. Use --check for read-only preflight."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import torch

import train_reward_gate_d as d


SEED = 2520000000
REFERENCE = d.ROOT / 'rl_runs/reward_study_d_2520000000'
OUTPUT = d.ROOT / 'rl_runs/reward_study_d0_2520000000'
EVAL = d.ROOT / 'diagnostics/reward_study_d_vs_d0_seed3500000000'
FINAL = 'update_0040.pth'
POOL = {**d.POOL, 'parent': d.BASE, 'v5': d.V5}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_history(history, fixed):
    if len(history) > 40:
        raise ValueError('More than 40 updates')
    for i, row in enumerate(history):
        metrics = row['metrics']
        if row['update'] != i + 1 or metrics['rejected'] or len(row['games']) != 16:
            raise ValueError(f'Invalid or rejected update {i+1}')
        if fixed and any(metrics[k] != .5 for k in ('alpha_min', 'alpha_mean', 'alpha_max')):
            raise ValueError(f'Unexpected applied alpha at update {i+1}')
        for j, game in enumerate(row['games']):
            if game['seed'] != SEED + 16*i + j or not game['replay_verified']:
                raise ValueError(f'Invalid seed or replay at update {i+1}')


def check_trace(expected, actual):
    if not expected['completed'] or not expected['actions']:
        raise ValueError('Incomplete D reference trace')
    for key in ('seed', 'learner_seat', 'opponents', 'completed', 'actions', 'result'):
        if expected[key] != actual[key]:
            raise ValueError(f"D0 differs from D before first update: seed={expected['seed']} field={key}")


def preflight():
    ref = read(REFERENCE/'manifest.json')
    history = read(REFERENCE/'history.json')
    check_history(history, fixed=False)
    if len(history) != 40 or ref['algorithm'] != 'D_meta_gate':
        raise ValueError('Expected completed D reference')
    previous = read(d.PARENT/'manifest.json')
    checks = dict(game_seed_base=SEED, games_per_update=16, updates=40,
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  engine=d.ENGINE_VERSION, rule_flags=d.RULE_FLAGS, device=previous['device'],
                  settings=previous['settings'], parent_state_sha256=d.sha(d.PARENT/'latest_state.pt'),
                  start_sha256=d.sha(d.BASE), rank_predictor_sha256=d.sha(d.RANK_MODEL),
                  pool_sha256={k: d.sha(v) for k, v in POOL.items()},
                  schedule={k: list(v) for k, v in d.TRAIN_TABLES.items()})
    for key, value in checks.items():
        if value != ref[key]:
            raise ValueError(f'D reference mismatch: {key}')
    if not shutil.which('node') or (ref['device'] == 'cuda' and not torch.cuda.is_available()):
        raise RuntimeError('The D environment requires Node.js and CUDA')
    for name, digest in ref['code_sha256'].items():
        if d.sha(d.ROOT/name) != digest:
            raise ValueError(f'Source differs from D: {name}')
    _, meta = d.load_public_checkpoint(REFERENCE/FINAL)
    if meta['training_manifest'] != ref or meta['rl_update'] != 40:
        raise ValueError('Wrong D checkpoint')
    traces = {}
    for i in range(16):
        path = REFERENCE/'traces'/f'game_{i:06d}.json'
        trace = read(path)
        if trace['seed'] != SEED+i or not trace['completed'] or not trace['actions']:
            raise ValueError(f'Invalid D trace: {path}')
        traces[path.name] = d.sha(path)
    manifest = dict(ref, algorithm='D0_fixed_half_shadow_gate', fixed_alpha=.5,
                    reference_sha256=d.sha(REFERENCE/FINAL), first_batch_sha256=traces,
                    code_sha256={**ref['code_sha256'], Path(__file__).name: d.sha(Path(__file__))})
    return manifest, previous


def verify_batch():
    for i in range(16):
        name = f'game_{i:06d}.json'
        check_trace(read(REFERENCE/'traces'/name), read(OUTPUT/'traces'/name))
    print('D0 vs D: first 16/16 action sequences identical.', flush=True)


def update_batch(state, trajectories, manifest):
    model, opt, critic, critic_opt, gate, gate_opt, rng = state
    device, settings, config = manifest['device'], manifest['settings'], manifest['gate']
    # Match D's RNG consumption, including the shared meta/PPO shuffle stream.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        shadow = d.meta_gate_step(model, critic, gate, gate_opt, trajectories, device, rng,
                                  inner_lr=config['meta_inner_lr'], sample_per_game=config['samples_per_game'])
    # The updater mixes terminal and unmodified boundary returns 50/50.
    metrics = d.value_update(model, opt, critic, critic_opt, trajectories, device,
                             settings['batch_size'], rng, settings['target_kl'])
    if metrics['rejected']:
        raise RuntimeError('KL guard rejected update. Stopped before checkpoint; investigate before retrying.')
    metrics.update(gate_meta=shadow, alpha_mean=.5, alpha_min=.5, alpha_max=.5)
    return metrics


def train(manifest, previous, resume):
    if OUTPUT.exists() and not resume:
        raise FileExistsError(f'{OUTPUT} already exists. Use --resume.')
    if resume and read(OUTPUT/'manifest.json') != manifest:
        raise ValueError('D0 resume manifest mismatch')
    device, settings = manifest['device'], manifest['settings']
    torch.manual_seed(SEED)
    random.seed(SEED)
    model, meta = d.load_public_checkpoint(d.BASE)
    if meta['training_manifest'] != previous or meta['rl_update'] != previous['updates']:
        raise ValueError('Parent checkpoint mismatch')
    model.to(device).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=0.)
    critic = d.PublicValue().to(device)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=settings['value_lr'], weight_decay=0.)
    gate = d.RewardGate(d.GLOBAL_SIZE).to(device)
    gate_opt = torch.optim.Adam(gate.parameters(), lr=manifest['gate']['learning_rate'])
    rng = np.random.default_rng()
    if not resume:
        prior = d.restore_state(d.PARENT/'latest_state.pt', model, opt, critic, critic_opt, rng, previous, device)
        if len(prior) != previous['updates'] or any(r['metrics']['rejected'] for r in prior):
            raise ValueError('Invalid parent history')
        reference, _ = d.load_public_checkpoint(d.BASE)
        if any(not torch.equal(w.cpu(), reference.state_dict()[k]) for k, w in model.state_dict().items()):
            raise ValueError('Parent actor and training state differ')
        torch.manual_seed(SEED)
        random.seed(SEED)
        rng = np.random.default_rng(SEED)
    state = model, opt, critic, critic_opt, gate, gate_opt, rng
    path = OUTPUT/'latest_state.pt'
    predictor = d.load_predictor()
    frozen = {name: d.PublicContextAgent(POOL[name]) for name in ('baseline_v6', 'historical_v6', 'parent')}
    frozen.update(v5=d.FullPolicyAgent(checkpoint=d.V5), phoenix=d.PhoenixDiscard(),
                  kobalab=d.NodeOpponent('kobalab'), manue=d.NodeOpponent('manue'))
    # Construct dependencies before restoring RNG, including a restart at update zero.
    if resume:
        history = d.load_state(path, *state, manifest)
        check_history(history, fixed=True)
        if history:
            verify_batch()
    else:
        OUTPUT.mkdir()
        (OUTPUT/'traces').mkdir()
        history = []
        d.atomic_json(OUTPUT/'manifest.json', manifest)
        d.save_state(path, *state, history, manifest)
    d.atomic_json(OUTPUT/'history.json', history)
    for update in range(len(history), 40):
        trajectories, games = [], []
        for i in range(update*16, (update+1)*16):
            seed = SEED+i
            table, seat, opponents = d.opponent_table(i, seed)
            trace = OUTPUT/'traces'/f'game_{i:06d}.json'
            traj, result, reward, ends = d.rollout(model, device, seed, seat, opponents, frozen, trace, predictor)
            trajectories.append((traj, reward, ends))
            games.append(dict(seed=seed, seat=seat, rank=result['ranks'][seat], score=result['scores'][seat],
                              reward=reward, decisions=len(traj), opponents=opponents, table=table,
                              trace=trace.name, replay_verified=True))
            print(f'D0 game {i+1}/640 rank={games[-1]["rank"]}', flush=True)
        if update == 0:
            verify_batch()
        metrics = update_batch(state, trajectories, manifest)
        history.append(dict(update=update+1, games=games, metrics=metrics))
        checkpoint = OUTPUT/f'update_{update+1:04d}.pth'
        temp = checkpoint.with_suffix('.pth.tmp')
        d.save_public_checkpoint(model, temp, rl_update=update+1, training_manifest=manifest)
        os.replace(temp, checkpoint)
        d.save_state(path, *state, history, manifest)
        d.atomic_json(OUTPUT/'history.json', history)
        print(f"D0 update {update+1}/40 alpha=0.5 KL={metrics['whole_rollout_kl']:.6g}", flush=True)


def evaluate(manifest):
    history = read(OUTPUT/'history.json')
    check_history(history, fixed=True)
    if len(history) != 40 or read(OUTPUT/'manifest.json') != manifest:
        raise ValueError('D0 has not completed 40 matched updates')
    verify_batch()
    _, meta = d.load_public_checkpoint(OUTPUT/FINAL)
    if meta['training_manifest'] != manifest or meta['rl_update'] != 40:
        raise ValueError('D0 checkpoint mismatch')
    args = [sys.executable, '-u', 'evaluate_v6_general.py', '--checkpoint', str(REFERENCE/FINAL),
            '--parent', str(OUTPUT/FINAL), '--reward-ab-tables', '--seed-base', '3500000000',
            '--seeds', '128', '--workers', '2', '--output', str(EVAL)]
    if EVAL.exists():
        args.append('--resume')
    subprocess.run(args, cwd=d.ROOT, check=True)
    report = read(EVAL/'report.json')
    if len(report['games']) != 512:
        raise ValueError('Incomplete evaluation')
    print('D minus D0 (negative favors D):', report['summary']['candidate_minus_parent']['mean_rank'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Verify inputs without starting any games')
    mode.add_argument('--train', action='store_true', help='Start a new D0 run')
    mode.add_argument('--resume', action='store_true', help='Resume D0 at its last complete update')
    mode.add_argument('--eval-only', action='store_true', help='Evaluate completed D vs D0')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate after training or resuming')
    args = parser.parse_args()
    if args.evaluate and not (args.train or args.resume):
        parser.error('--evaluate requires --train or --resume')
    torch.set_num_threads(1)
    manifest, previous = preflight()
    print('D reference verified. D0 output:', OUTPUT, flush=True)
    if args.train or args.resume:
        train(manifest, previous, args.resume)
    if args.evaluate or args.eval_only:
        evaluate(manifest)


if __name__ == '__main__':
    main()
