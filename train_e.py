"""E study. All workloads require an explicit command. check is read-only."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch

import evaluate_v6_general as arena
import train_v6_external_timed as pool
from env_adapter import ENGINE_VERSION, RULE_FLAGS, ROOT
from e_outcomes import extract, fit, split
from e_policy import EAgent, EPolicy, OBJECTIVES, heads, ARMS, LEARNED, BETA, FLOOR, CLIP
from e_probe_data import CAL_FILES, calibration_scale
from expanded_rollout import rollout
from train_v6_value_stage4 import sha, atomic_json
from v6_guarded_update import guarded_update
from v6_public_policy import load_public_checkpoint, PublicContextAgent, collate_public

SOURCE = ROOT/'rl_runs/reward_study_d_2520000000'
E1 = ROOT/'rl_runs/e1_outcomes_v2'
FILES = {**pool.POOL, 'parent': pool.BASE, 'v5': pool.V5}
SEEDS = (2600000000, 2610000000, 2620000000, 2630000000, 2640000000)
DEVICE = 'cuda'
TRACES = [SOURCE/'traces'/f'game_{i:06d}.json' for i in range(640)]


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def prepare(folder, manifest):
    if folder.exists():
        if load(folder/'manifest.json') != manifest:
            raise ValueError(f'Manifest differs, refusing to mix results in {folder}')
    else:
        folder.mkdir()
        atomic_json(folder/'manifest.json', manifest)


def provenance():
    old = load(SOURCE/'manifest.json')
    history = load(SOURCE/'history.json')
    games = [g for row in history for g in row['games']]
    if (len(history) != 40 or any(row['metrics']['rejected'] for row in history) or
            len(games) != 640 or any(g['seed'] != 2520000000+i or g['trace'] != TRACES[i].name
                                    or not g['replay_verified'] for i, g in enumerate(games))):
        raise ValueError('Expected 640 verified original D training games')
    if old['rule_flags'] != RULE_FLAGS or old['engine'] != ENGINE_VERSION:
        raise ValueError('Engine or rules changed')
    files = {name: sha(p) for name, p in FILES.items()}
    if files != old['pool_sha256'] or sha(pool.RANK_MODEL) != old['rank_predictor_sha256']:
        raise ValueError('Opponent pool or auxiliary predictor changed')
    names = set(old['code_sha256']) | {'e_policy.py', 'e_outcomes.py', 'e_gate_features.py', 'defensive_policy.py', 'e_probe_data.py', 'train_e.py',
              'evaluate_v6_general.py', 'play_match.py', 'style_opponents.py', 'evaluate_external_mortal.py'}
    hashes = {name: sha(ROOT/name) for name in sorted(names)}
    for k, v in old['code_sha256'].items():
        if hashes[k] != v:
            raise ValueError(f'D dependency changed: {k}')
    return dict(version=2, calibration_source=[sha(p) for p in CAL_FILES], pool=files, code=hashes, torch=str(torch.__version__), numpy=np.__version__,
                engine=ENGINE_VERSION, rules=RULE_FLAGS, objectives=list(OBJECTIVES),
                traces=[sha(p) for p in TRACES], validation_indices=split()[1],
                seed=4101, epochs=3, head_lr=.0003, device=DEVICE)


def run_heads(meta):
    if (E1/'complete.json').exists():
        raise FileExistsError(f'E1 already exists: {E1}. Keep the existing experiment isolated.')
    prepare(E1, meta)
    torch.manual_seed(4101)
    base, _ = load_public_checkpoint(pool.BASE)
    history = []

    def record(model, metrics, best):
        history.append(metrics)
        if best:
            save(E1/'best.pt', dict(heads=model.state_dict(), metrics=metrics, manifest=meta))
        atomic_json(E1/'history.json', history)

    cache = E1/'features'
    cache.mkdir(exist_ok=True)
    fit(base.to(DEVICE).eval(), TRACES, DEVICE, record, cache, save)
    best = torch.load(E1/'best.pt', map_location='cpu', weights_only=True)
    predictors = heads(base.width).eval()
    predictors.load_state_dict(best['heads'])
    scale = calibration_scale(base.cpu(), predictors)
    atomic_json(E1/'complete.json', dict(best_sha256=sha(E1/'best.pt'), epochs=len(history), scale=scale))


def check_heads(meta):
    done = load(E1/'complete.json')
    if (done['epochs'] != 3 or done['best_sha256'] != sha(E1/'best.pt')
            or load(E1/'manifest.json') != meta):
        raise ValueError('E1 is incomplete or incompatible')
    ck = torch.load(E1/'best.pt', map_location='cpu', weights_only=True)
    if ck['manifest'] != meta:
        raise ValueError('Unexpected E1 checkpoint')
    scores = ck['metrics']
    if any(v >= b for v, b in zip(scores['mse'], scores['constant_mse'], strict=True)):
        raise ValueError(f'At least one E1 head failed to beat its training-mean baseline: {scores}')
    ck["scale"] = done["scale"]
    return ck


def build(arm, ck):
    base, _ = load_public_checkpoint(pool.BASE)
    predictors = heads(base.width)
    predictors.load_state_dict(ck['heads'])
    return EPolicy(base, predictors, arm, scale=ck["scale"])


def folder(arm, seed):
    return ROOT/'rl_runs'/f'e_policy_v2_{arm}_{seed}'


def settings(arm, seed):
    return dict(arm=arm, seed=seed, e1=sha(E1/'best.pt'), updates=40, games_per_update=16,
                actor_lr=2e-6, gate_lr=.001, target_kl=.01, batch_size=32, epochs=1, beta=BETA, floor=FLOOR, clip=CLIP,
                scale=load(E1/'complete.json')['scale'], temperature=1.,
                schedule={k:list(v) for k,v in pool.TRAIN_TABLES.items()})


def train(arm, seed, ck, stop):
    out, config = folder(arm, seed), settings(arm, seed)
    prepare(out, config)
    (out/'traces').mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = build(arm, ck).to(DEVICE)
    groups = [dict(params=model.base.actor.parameters(), lr=config['actor_lr'])]
    if arm in LEARNED:
        groups.append(dict(params=model.gate.parameters(), lr=config['gate_lr']))
    opt = torch.optim.AdamW(groups, weight_decay=0.)
    predictor = pool.load_predictor()
    frozen = {k: PublicContextAgent(FILES[k]) for k in ('baseline_v6','historical_v6','parent')}
    frozen.update(v5=pool.FullPolicyAgent(checkpoint=pool.V5), phoenix=pool.PhoenixDiscard(),
                  kobalab=pool.NodeOpponent('kobalab'), manue=pool.NodeOpponent('manue'))
    latest = out/'latest.pt'
    history = []
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if saved['config'] != config or saved['arm'] != arm:
            raise ValueError('Resume mismatch')
        model.base.actor.load_state_dict(saved['actor'])
        model.gate.load_state_dict(saved['gate'])
        model.anchor.load_state_dict(saved['anchor'])
        opt.load_state_dict(saved['optimizer'])
        history = saved['history']
        atomic_json(out/'history.json', history)
    for u in range(len(history), stop):
        games, batch, weights, priors = [], [], [], []
        for i in range(16*u, 16*u+16):
            game_seed = seed+i
            # Reset the action stream each game so earlier trajectory lengths cannot shift it.
            torch.manual_seed(game_seed)
            random.seed(game_seed)
            table, seat, opponents = pool.opponent_table(i, game_seed)
            path = out/'traces'/f'game_{i:06d}.json'
            traj, result, terminal, _ = rollout(model, DEVICE, game_seed, seat, opponents, frozen, path, predictor)
            if not traj:
                raise ValueError('No learner decisions')
            batch.append((traj, terminal))
            games.append(dict(seed=game_seed, table=table, seat=seat, rank=result['ranks'][seat],
                              decisions=len(traj), replay_verified=True))
            with torch.no_grad():
                states = [s for s, _, _ in traj]
                for j in range(0, len(states), 32):
                    tensors = tuple(t.to(DEVICE) for t in collate_public(states[j:j+32]))
                    weights.append(model.components(*tensors)[1].cpu().numpy())
                    priors.append(model.prior(tensors[1]).cpu().numpy())
            print(f'{arm} game {i+1}/{16*stop}', flush=True)
        metrics = guarded_update(model, opt, batch, DEVICE, config['batch_size'], config['epochs'],
                                 np.random.default_rng([seed,u]), config['target_kl'])
        if metrics['rejected']:
            atomic_json(out/'rejection.json', dict(update=u+1, metrics=metrics))
            raise RuntimeError('KL guard rejected update; previous checkpoint retained')
        w = np.concatenate(weights)
        residual = w - np.concatenate(priors)
        metrics.update(weight_mean=w.mean(0).tolist(), weight_std=w.std(0).tolist(),
                       residual_std=residual.std(0).tolist(), residual_mae=np.abs(residual).mean(0).tolist())
        history.append(dict(update=u+1, games=games, metrics=metrics))
        json.dumps(history, allow_nan=False)
        if u+1 in (10,40):
            save(out/f'policy_{u+1:04d}.pt', dict(config=config, update=u+1,
                 actor=model.base.actor.state_dict(), gate=model.gate.state_dict(), anchor=model.anchor.state_dict()))
        save(latest, dict(config=config, arm=arm, actor=model.base.actor.state_dict(),
                          gate=model.gate.state_dict(), anchor=model.anchor.state_dict(), optimizer=opt.state_dict(), history=history))
        atomic_json(out/'history.json', history)
        print(f'{arm} update {u+1}: {metrics}', flush=True)


def load_agent(name, seed, count, ck, candidate_arm):
    if name == 'E0':
        return PublicContextAgent(pool.BASE), sha(pool.BASE)
    arm = candidate_arm if name in ('equal', 'prior') else name
    path = folder(arm, seed)/f'policy_{count:04d}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['config'] != settings(arm, seed) or saved['update'] != count:
        raise ValueError(f'Wrong checkpoint: {path}')
    model = build(arm, ck)
    model.base.actor.load_state_dict(saved['actor'])
    model.gate.load_state_dict(saved['gate'])
    model.anchor.load_state_dict(saved['anchor'])
    return EAgent(model, equal=name == 'equal', prior_only=name == 'prior'), sha(path)


class AuditAgent(EAgent):
    def choose(self, view):
        action, details = self.decide(view)
        self.records.append(dict(**details, wind=int(view.round_wind),
                                 score_gap=int(view.scores[view.player_id]-max(view.scores))))
        return action


def evaluate(arm, seed, ck, opponent, pilot):
    count = 10 if pilot else 40
    start = (3700000000 if pilot else 3900000000) + SEEDS.index(seed)*20000000
    seeds = [start+i*104729 for i in range(128)]
    candidate, c_hash = load_agent(arm, seed, count, ck, arm)
    parent, p_hash = load_agent(opponent, seed, count, ck, arm)
    dest = ROOT/'diagnostics'/f'e_v2_{arm}_vs_{opponent}_{seed}_u{count}'
    prepare(dest, dict(candidate=c_hash, parent=p_hash, opponent=opponent, update=count, seeds=seeds,
                       e1=sha(E1/'best.pt'), tables={k:list(v) for k,v in arena.REWARD_AB_TABLES.items()},
                       primary=f'{arm} minus opponent mean rank; negative favors E3'))
    for name in ('blocks','traces'):
        (dest/name).mkdir(exist_ok=True)
    torch.use_deterministic_algorithms(True)
    arena.TABLES = arena.REWARD_AB_TABLES
    audit = AuditAgent(candidate.model)
    arena.AGENTS.update(candidate=audit, parent=parent, kobalab=pool.NodeOpponent('kobalab'),
                        manue=pool.NodeOpponent('manue'), phoenix=pool.PhoenixDiscard(),
                        cautious=arena.CautiousAgent(), calling=arena.CallingAgent())
    rows, changes, weights, prior_changes, residuals = [], [], [], [], []
    for index, s in enumerate(seeds):
        block = dest/'blocks'/f'{s}.json'
        if not block.exists():
            audit.records = []
            games = [arena.play_match(index, s, seat, dest) for seat in range(4)]
            atomic_json(block, dict(games=games, decisions=audit.records))
        result = load(block)
        if any(not (dest/r['trace']).is_file() for r in result['games']):
            raise ValueError('Missing evaluation trace')
        rows.extend(result['games'])
        for rec in result['decisions']:
            if rec['alternatives'] < 2:
                continue
            prior_changes.append(rec['changed_vs_prior'])
            residuals.append(np.subtract(rec['weights'], rec['prior']))
            weights.append(rec['weights'])
            changes.append(rec['changed_vs_equal'])
        atomic_json(dest/'progress.json', dict(completed=len(rows), total=512))
        print(f'{len(rows)}/512', flush=True)
    scores = arena.summary(rows, seeds)
    scores['gate'] = dict(weights=OBJECTIVES, mean=np.mean(weights,0).tolist(), std=np.std(weights,0).tolist(),
                          residual_std=np.std(residuals,0).tolist(), residual_mae=np.abs(residuals).mean(0).tolist(),
                          decisions=len(changes), changed_vs_equal=sum(changes), changed_vs_prior=sum(prior_changes))
    atomic_json(dest/'report.json', dict(manifest=load(dest/'manifest.json'), summary=scores, games=rows))
    print(scores['candidate_minus_parent'], scores['gate'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['check','heads','pilot','full','eval'])
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--repeat', type=int, choices=range(1,6), default=1)
    parser.add_argument('--against', choices=['E0', *ARMS, 'equal','prior'], default=None)
    parser.add_argument('--pilot-eval', action='store_true')
    args = parser.parse_args()
    if args.stage in ('pilot','full') and not args.arm:
        parser.error('pilot and full require --arm')
    if args.stage in ('check','heads') and args.arm:
        parser.error('Unexpected --arm')
    if args.stage == 'eval' and (args.arm or 'E3') == (args.against or 'E2'):
        parser.error('Select two different arms')
    if (args.against or args.pilot_eval) and args.stage != 'eval':
        parser.error('Evaluation options require eval')
    if args.stage in ('check','heads') and args.repeat != 1:
        parser.error('E1 is shared across repeats')
    torch.set_num_threads(1)
    seed = SEEDS[args.repeat-1]
    if not torch.cuda.is_available() or not shutil.which('node'):
        raise RuntimeError('E requires the project CUDA and Node.js environment')
    meta = provenance()
    if args.stage == 'check':
        pool.PhoenixDiscard()
        pool.load_predictor()
        base, _ = load_public_checkpoint(pool.BASE)
        x, y = extract(base, load(TRACES[0]), 'cpu')
        print('E0 and 640 trace hashes verified. First replay:', tuple(x.shape), tuple(y.shape))
        if (E1/'complete.json').exists():
            print('E1:', check_heads(meta)['metrics'])
    elif args.stage == 'heads':
        run_heads(meta)
    else:
        ck = check_heads(meta)
        if args.stage == 'eval':
            evaluate(args.arm or 'E3', seed, ck, args.against or 'E2', args.pilot_eval)
        else:
            train(args.arm, seed, ck, 10 if args.stage == 'pilot' else 40)


if __name__ == '__main__':
    main()
