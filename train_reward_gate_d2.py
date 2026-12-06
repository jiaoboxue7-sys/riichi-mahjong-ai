"""D2 cumulative ablations. Only check and summary are read-only commands."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from contextlib import contextmanager

import numpy as np
import torch

import train_reward_gate_d as d
import train_reward_gate_d0 as control
from train_reward_gate_d0 import SEED, POOL, FINAL, read
from reward_gate_d2 import make_gate, meta_gate_step
from reward_gate_d2_stats import gate_stats, optimizer_stats


# Each row changes one factor relative to its predecessor. Original D is the baseline.
ARMS = {
    'A': dict(random_output=False, samples_per_game=8, normalize=False),
    'B': dict(random_output=True, samples_per_game=8, normalize=False),
    'C': dict(random_output=True, samples_per_game=32, normalize=False),
    'N': dict(random_output=True, samples_per_game=32, normalize=True),
}
PILOT = 10
EVAL_SEED = 3600000000


def output(arm):
    return d.ROOT / 'rl_runs' / f'reward_study_d2_{arm}_{SEED}'


def make_manifest(base, arm):
    config = dict(base['gate'], **ARMS[arm], eps=1e-10, init_seed=SEED,
                  output_init_std=.02 if ARMS[arm]['random_output'] else 0.)
    manifest = dict(base, algorithm='D2_meta_gate', arm=arm, gate=config,
                    sampling='D legacy eight plus independent extra samples per update',
                    pilot_updates=PILOT)
    del manifest['fixed_alpha']
    manifest['code_sha256'] = dict(base['code_sha256'])
    for name in (Path(__file__).name, 'reward_gate_d2.py', 'reward_gate_d2_stats.py'):
        manifest['code_sha256'][name] = d.sha(d.ROOT/name)
    return manifest


class NestedSampler:
    """Keep the original eight samples and exactly the original PPO RNG consumption."""
    def __init__(self, rng, update):
        self.rng = rng
        self.extra = np.random.default_rng([SEED, update, 32])

    def permutation(self, n):
        return self.rng.permutation(n)

    def choice(self, n, size, replace=False):
        if replace or size != min(n, 32):
            raise ValueError('Unexpected meta sampling request')
        first = self.rng.choice(n, min(n, 8), replace=False)
        if len(first) == size:
            return first
        remaining = np.delete(np.arange(n), first)
        return np.concatenate((first, self.extra.choice(remaining, size-len(first), replace=False)))


def verify_batch(out):
    for i in range(16):
        name = f'game_{i:06d}.json'
        control.check_trace(read(control.REFERENCE/'traces'/name), read(out/'traces'/name))
    print('Verified all 16 initial D action sequences.', flush=True)


@torch.no_grad()
def predict(gate, features, device):
    return gate(torch.as_tensor(features, device=device, dtype=torch.float32)).cpu().numpy()


def save_probe(out, trajectories, gate, device):
    # A shared diagnostic panel, not held-out evidence. Subtract initial weights
    # in probability space so random initialization alone cannot win the screen.
    features = np.stack([s.global_state for traj, _, _ in trajectories for s, _, _ in traj])
    initial = predict(gate, features, device)
    path = out/'probe.npz'
    np.savez(path, features=features, initial=initial)
    return features, initial, d.sha(path)


def load_probe(out, history):
    path = out/'probe.npz'
    digest = d.sha(path)
    if any(row['metrics']['probe_sha256'] != digest for row in history):
        raise ValueError('Fixed diagnostic panel changed')
    with np.load(path, allow_pickle=False) as data:
        return data['features'], data['initial'], digest


def update_batch(state, trajectories, manifest, update, probe):
    model, opt, critic, critic_opt, gate, gate_opt, rng = state
    device, settings, config = manifest['device'], manifest['settings'], manifest['gate']
    sampler = rng if config['samples_per_game'] == 8 else NestedSampler(rng, update)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        meta = meta_gate_step(model, critic, gate, gate_opt, trajectories, device, sampler,
                              inner_lr=config['meta_inner_lr'], sample_per_game=config['samples_per_game'],
                              normalize=config['normalize'])
    targets, alphas = d.adapt_targets(gate, trajectories, device)
    stats = gate_stats(trajectories, alphas)
    features, initial, digest = probe
    current = predict(gate, features, device)
    stats.update(gate_meta=meta, gate_adam=optimizer_stats(gate, gate_opt),
                 probe_sha256=digest, probe_std=float(current.std()),
                 probe_initial_std=float(initial.std()), probe_delta_std=float((current-initial).std()))
    json.dumps(stats, allow_nan=False)
    metrics = d.value_update(model, opt, critic, critic_opt, targets, device,
                             settings['batch_size'], rng, settings['target_kl'])
    if metrics['rejected']:
        raise RuntimeError('KL rejected update. Stopped at previous accepted checkpoint.')
    return {**metrics, **stats}


def train(manifest, previous, stop):
    arm, config = manifest['arm'], manifest['gate']
    out = output(arm)
    resume = out.exists()
    if resume and read(out/'manifest.json') != manifest:
        raise ValueError(f'{arm}: different code or settings, refusing to resume')
    if stop == 40 and (not resume or not (out/'update_0010.pth').exists()):
        raise ValueError('Complete the 10-update pilot before extending an arm')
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
    gate = make_gate(d.GLOBAL_SIZE, config['random_output'], SEED).to(device)
    gate_opt = torch.optim.Adam(gate.parameters(), lr=config['learning_rate'], eps=config['eps'])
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
    path = out/'latest_state.pt'
    predictor = d.load_predictor()
    frozen = {name: d.PublicContextAgent(POOL[name]) for name in ('baseline_v6', 'historical_v6', 'parent')}
    frozen.update(v5=d.FullPolicyAgent(checkpoint=d.V5), phoenix=d.PhoenixDiscard(),
                  kobalab=d.NodeOpponent('kobalab'), manue=d.NodeOpponent('manue'))
    # Construct dependencies before restoring RNG, including a restart at update zero.
    if resume:
        history = d.load_state(path, *state, manifest)
        control.check_history(history, fixed=False)
        if stop == 40 and len(history) < PILOT:
            raise ValueError('Resume the incomplete pilot before extending it')
        if history:
            verify_batch(out)
            probe = load_probe(out, history)
    else:
        out.mkdir()
        (out/'traces').mkdir()
        history = []
        d.atomic_json(out/'manifest.json', manifest)
        d.save_state(path, *state, history, manifest)
    d.atomic_json(out/'history.json', history)
    for update in range(len(history), stop):
        trajectories, games = [], []
        for i in range(update*16, (update+1)*16):
            seed = SEED+i
            table, seat, opponents = d.opponent_table(i, seed)
            trace = out/'traces'/f'game_{i:06d}.json'
            traj, result, reward, ends = d.rollout(model, device, seed, seat, opponents, frozen, trace, predictor)
            trajectories.append((traj, reward, ends))
            games.append(dict(seed=seed, seat=seat, rank=result['ranks'][seat], score=result['scores'][seat],
                              reward=reward, decisions=len(traj), opponents=opponents, table=table,
                              trace=trace.name, replay_verified=True))
            print(f'{arm} game {i+1}/{16*stop} rank={games[-1]["rank"]}', flush=True)
        if update == 0:
            verify_batch(out)
            probe = save_probe(out, trajectories, gate, device)
        metrics = update_batch(state, trajectories, manifest, update, probe)
        json.dumps(metrics, allow_nan=False)
        history.append(dict(update=update+1, games=games, metrics=metrics))
        checkpoint = out/f'update_{update+1:04d}.pth'
        temp = checkpoint.with_suffix('.pth.tmp')
        d.save_public_checkpoint(model, temp, rl_update=update+1, training_manifest=manifest)
        os.replace(temp, checkpoint)
        gate_path = out/f'gate_{update+1:04d}.pt'
        gate_temp = gate_path.with_suffix('.pt.tmp')
        torch.save(dict(update=update+1, gate=gate.state_dict(), optimizer=gate_opt.state_dict(),
                        metrics=metrics['gate_meta']), gate_temp)
        os.replace(gate_temp, gate_path)
        d.save_state(path, *state, history, manifest)
        d.atomic_json(out/'history.json', history)
        print(f"{arm} update {update+1}/{stop} std={metrics['alpha_std']:.7f} "
              f"learned_std={metrics['probe_delta_std']:.7f} KL={metrics['whole_rollout_kl']:.6g}", flush=True)


def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], cwd=d.ROOT, check=True)


def validate_run(folder, manifest, count, fixed=False):
    if read(folder/'manifest.json') != manifest:
        raise ValueError(f'Run manifest differs: {folder}')
    history = read(folder/'history.json')
    control.check_history(history, fixed)
    if len(history) < count:
        raise ValueError(f'Incomplete {folder.name}: {len(history)}/{count}')
    verify_batch(folder)
    _, meta = d.load_public_checkpoint(folder/f'update_{count:04d}.pth')
    if meta['training_manifest'] != manifest or meta['rl_update'] != count:
        raise ValueError(f'Checkpoint does not match {folder.name}')
    return history


def validate_report(folder, candidate, parent, seed):
    report = read(folder/'report.json')
    m = report['manifest']
    if m != read(folder/'manifest.json') or m['seeds'] != [seed+i*104729 for i in range(128)]:
        raise ValueError('Unexpected evaluation manifest or seeds')
    for role, path in [('candidate', candidate), ('parent', parent)]:
        if m['checkpoints'][role]['sha256'] != d.sha(path):
            raise ValueError(f'Wrong {role} checkpoint in report')
    pairs = {(s, seat) for s in m['seeds'] for seat in range(4)}
    if (len(report['games']) != 512 or {(g['seed'], g['seat']) for g in report['games']} != pairs
            or not all(g['players'][k]['replay_verified'] for g in report['games'] for k in ('candidate','parent'))):
        raise ValueError('Incomplete or unverified evaluation')
    print(folder.name, 'candidate minus parent:', report['summary']['candidate_minus_parent']['mean_rank'])


def screen(base):
    # Separate processes release GPU memory and Node opponents after each arm.
    if not (control.EVAL/'report.json').exists():
        mode = '--resume' if control.OUTPUT.exists() else '--train'
        run('train_reward_gate_d0.py', mode, '--evaluate')
    validate_run(control.OUTPUT, base, 40, fixed=True)
    validate_report(control.EVAL, control.REFERENCE/FINAL, control.OUTPUT/FINAL, 3500000000)
    for arm in ARMS:
        run(Path(__file__).name, 'pilot', arm)
    summary(base)


def summary(base):
    print('Update 10 | fixed-panel std at initialization / after learning / change across states')
    reference_features = None
    for arm in ARMS:
        folder = output(arm)
        if not (folder/'history.json').exists():
            print(arm, 'not started')
            continue
        history = read(folder/'history.json')
        if len(history) < PILOT:
            print(arm, f'{len(history)}/{PILOT}')
            continue
        history = validate_run(folder, make_manifest(base, arm), PILOT)
        features, _, _ = load_probe(folder, history)
        if reference_features is None:
            reference_features = features
            gate = d.RewardGate(d.GLOBAL_SIZE)
            original = torch.load(control.REFERENCE/'gate_0010.pt', map_location='cpu', weights_only=True)
            gate.load_state_dict(original['gate'])
            std = predict(gate.to(base['device']), features, base['device']).std()
            print(f'D   0.0000000 / {std:.7f} / {std:.7f}')
        elif not np.array_equal(reference_features, features):
            raise ValueError('Probe features differ across arms')
        m = history[PILOT-1]['metrics']
        print(f"{arm}   {m['probe_initial_std']:.7f} / {m['probe_std']:.7f} / {m['probe_delta_std']:.7f}"
              f"   current batch p05/p95={m['alpha_p05']:.6f}/{m['alpha_p95']:.6f}")
    print('Diagnostic only. Do not select by spread or training rank alone.')


def evaluate(manifest):
    arm = manifest['arm']
    folder = output(arm)
    validate_run(folder, manifest, 40)
    dest = d.ROOT/'diagnostics'/f'reward_study_d2_{arm}_vs_d0_seed{EVAL_SEED}'
    candidate, parent = folder/FINAL, control.OUTPUT/FINAL
    if not (dest/'report.json').exists():
        run('evaluate_v6_general.py', '--checkpoint', candidate, '--parent', parent,
            '--reward-ab-tables', '--seed-base', EVAL_SEED, '--seeds', 128,
            '--workers', 2, '--output', dest, *(['--resume'] if dest.exists() else []))
    validate_report(dest, candidate, parent, EVAL_SEED)


@contextmanager
def exclusive(name):
    # OS releases the file lock even after Ctrl+C. The empty lock file is reusable.
    import msvcrt
    path = d.ROOT/'rl_runs'/f'reward_study_d2_{name}.lock'
    with path.open('a+b') as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError(f'Another {name} run holds {path}') from error
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'screen', 'pilot', 'summary', 'finish', 'evaluate'))
    parser.add_argument('arm', nargs='?', choices=ARMS)
    args = parser.parse_args()
    if bool(args.arm) != (args.mode in ('pilot', 'finish', 'evaluate')):
        parser.error('Only pilot, finish and evaluate require an arm: A, B, C or N')
    torch.set_num_threads(1)
    base, previous = control.preflight()
    if args.mode == 'check':
        d.PhoenixDiscard()  # Also exercises the project-local h5py dependency.
        d.load_predictor()
        original = torch.load(control.REFERENCE/'gate_0010.pt', map_location='cpu', weights_only=True)
        d.RewardGate(d.GLOBAL_SIZE).load_state_dict(original['gate'])
        if control.OUTPUT.exists() and read(control.OUTPUT/'manifest.json') != base:
            raise ValueError('Existing D0 run differs from current preflight')
        print('D source, weights, reference traces and runtime verified. D0:', control.OUTPUT)
        for arm in ARMS:
            manifest = make_manifest(base, arm)
            if output(arm).exists() and read(output(arm)/'manifest.json') != manifest:
                raise ValueError(f'{arm}: existing manifest mismatch')
            print(arm, ARMS[arm], output(arm))
        return
    if args.mode == 'summary':
        summary(base)
        return
    with exclusive(args.arm or 'screen'):
        if args.mode == 'screen':
            screen(base)
            return
        manifest = make_manifest(base, args.arm)
        if args.mode == 'pilot':
            train(manifest, previous, PILOT)
            return
        validate_run(control.OUTPUT, base, 40, fixed=True)
        if args.mode == 'finish':
            train(manifest, previous, 40)
            torch.cuda.empty_cache()
        evaluate(manifest)


if __name__ == '__main__':
    main()
