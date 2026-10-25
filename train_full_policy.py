"""Full hanchan demonstrations followed by win-only Monte Carlo PPO.

The teacher initializes actions; RL has no teacher labels or shanten reward.
One learning seat plays against three fixed shanten baselines, rotating seats.
Return = 1 if that seat wins its current round, otherwise 0. gamma = 1.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F

from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS
from full_policy import (FullGamePolicy, FullPolicyAgent, action_features, collate,
                         encode, save_policy)
from match_agents import BaselineAgent
from play_match import match_result, run_match


def teacher_data(games, seed_start):
    data, labels, counts = [], [], Counter()
    teacher = BaselineAgent()
    for n in range(games):
        adapter = MatchAdapter(seed_start + n)
        views = adapter.views()
        while not adapter.env.done():
            choices = {}
            for pid, view in views.items():
                choice = teacher.choose(view)
                choices[pid] = choice
                x = encode(view)
                if len(x.indices) > 1:
                    target = action_features(view.candidates[choice], view.drawn_tile)
                    index = next(i for i, f in enumerate(x.actions) if np.array_equal(f, target))
                    data.append(x)
                    labels.append(index)
                    counts[view.candidates[choice].kind] += 1
            views = adapter.step(choices)
        match_result(adapter)  # Verify actual complete hanchan and settlement.
        if (n + 1) % 8 == 0:
            print(f'demonstrations {n+1}/{games}: {len(data)} decisions', flush=True)
    return data, labels, dict(counts)


def imitate(model, optimizer, data, labels, epochs, rng):
    for epoch in range(epochs):
        order = rng.permutation(len(data))
        total_loss = correct = 0
        for start in range(0, len(data), 256):
            ids = order[start:start+256]
            logits, _ = model(*collate([data[i] for i in ids]))
            y = torch.tensor([labels[i] for i in ids])
            # Response opportunities greatly outnumber win/riichi decisions.
            # Extra weight preserves rare demonstrated win/riichi actions.
            kinds = [int(data[i].actions[labels[i], :12].argmax()) for i in ids]
            weights = torch.tensor([3. if k in (4, 5, 6) else 1. for k in kinds])
            loss = (F.cross_entropy(logits, y, reduction='none') * weights).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(ids)
            correct += int((logits.argmax(-1) == y).sum())
        print(f'initialization epoch={epoch+1} loss={total_loss/len(data):.4f} '
              f'action_accuracy={correct/len(data):.4f}', flush=True)


def round_returns(records, events, learner):
    """Assign terminal *round* wins; never propagate a later hand's win back."""
    reward = float(any(e['type'] == 'hora' and e['actor'] == learner for e in events))
    return [(*record, reward) for record in records]


def rollout(model, seed, learner, temperature=1.):
    adapter = MatchAdapter(seed)
    teacher = BaselineAgent()
    views = adapter.views()
    pending, completed, round_events = [], [], []
    cursor = len(adapter.env.mjai_log)
    kinds, opportunities = Counter(), Counter()
    while not adapter.env.done():
        if adapter.steps >= 20000:
            raise RuntimeError('Training match did not finish')
        choices = {}
        for pid, view in views.items():
            if pid != learner:
                choices[pid] = teacher.choose(view)
                continue
            x = encode(view)
            for kind in {a.kind for a in view.candidates}:
                opportunities[kind] += 1
            if len(x.indices) == 1:
                index = 0
            else:
                with torch.no_grad():
                    logits, value = model(*collate([x]))
                    distribution = Categorical(logits=logits[0] / temperature)
                    selected = distribution.sample()
                    index = int(selected)
                    pending.append((x, index, float(distribution.log_prob(selected)), float(value[0])))
            choice = x.indices[index]
            kinds[view.candidates[choice].kind] += 1
            choices[pid] = choice
        views = adapter.step(choices)
        log = adapter.env.mjai_log
        new_events = log[cursor:]
        cursor = len(log)
        for event in new_events:
            round_events.append(event)
            if event['type'] == 'end_kyoku':
                completed.extend(round_returns(pending, round_events, learner))
                pending, round_events = [], []
    if pending:
        raise AssertionError('Unsettled training round')
    result = match_result(adapter)
    return completed, result, dict(kinds), dict(opportunities)


def ppo_update(model, optimizer, records, rng, epochs=3, temperature=1.):
    if not records:
        raise ValueError('No policy decisions collected')
    old_logs = torch.tensor([r[2] for r in records])
    targets = torch.tensor([r[4] for r in records])
    advantages = targets - torch.tensor([r[3] for r in records])
    # One shared normalization across the on-policy batch, not per winning round.
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    totals = np.zeros(4)
    updates = 0
    for _ in range(epochs):
        order = rng.permutation(len(records))
        for start in range(0, len(records), 256):
            ids = order[start:start+256]
            logits, values = model(*collate([records[i][0] for i in ids]))
            distribution = Categorical(logits=logits / temperature)
            chosen = torch.tensor([records[i][1] for i in ids])
            log_probs = distribution.log_prob(chosen)
            ratio = (log_probs - old_logs[ids]).exp()
            unclipped = ratio * advantages[ids]
            clipped = ratio.clamp(.8, 1.2) * advantages[ids]
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = F.mse_loss(values, targets[ids])
            entropy = distribution.entropy().mean()
            loss = actor_loss + .5 * value_loss - .003 * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            totals += [float(actor_loss.detach()), float(value_loss.detach()),
                       float(entropy.detach()), float((old_logs[ids] - log_probs).mean().detach())]
            updates += 1
    return dict(zip(('actor_loss', 'value_loss', 'entropy', 'approx_kl'), (totals / updates).tolist()))


def evaluate(model, seeds, trace_dir=None, agent=None):
    agent = agent if agent is not None else FullPolicyAgent(model)
    rows = []
    for seed in seeds:
        for seat in range(4):
            agents = {p: agent if p == seat else BaselineAgent() for p in range(4)}
            path = None if trace_dir is None else Path(trace_dir) / f'seed{seed}_seat{seat}.json'
            result = run_match(seed, agents, output=path)['result']
            rows.append({'seed': seed, 'seat': seat, 'rounds': result['rounds'],
                         'wins': result['wins'][seat], 'deal_ins': result['deal_in_rounds'][seat],
                         'rank': result['ranks'][seat], 'score': result['scores'][seat]})
    rounds = sum(r['rounds'] for r in rows)
    return {'matches': len(rows), 'rounds': rounds, 'wins': sum(r['wins'] for r in rows),
            'win_rate': sum(r['wins'] for r in rows) / rounds,
            'deal_in_rate': sum(r['deal_ins'] for r in rows) / rounds,
            'mean_rank': float(np.mean([r['rank'] for r in rows])),
            'mean_score': float(np.mean([r['score'] for r in rows])), 'matches_detail': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('full_policy_results'))
    p.add_argument('--seed', type=int, default=20261019)
    p.add_argument('--demo-games', type=int, default=64)
    p.add_argument('--bc-epochs', type=int, default=24)
    p.add_argument('--rl-games', type=int, default=128)
    p.add_argument('--batch-games', type=int, default=8)
    p.add_argument('--validation-seeds', type=int, default=3)
    p.add_argument('--test-seeds', type=int, default=8)
    p.add_argument('--initialize-from', type=Path,
                   help='Continue from policy weights, with a fresh optimizer and RNG')
    p.add_argument('--rl-seed-start', type=int, default=20000)
    p.add_argument('--validation-seed-start', type=int, default=30000)
    p.add_argument('--test-seed-start', type=int, default=40000)
    p.add_argument('--local-patterns', action='store_true')
    p.add_argument('--temperature', type=float, default=1.)
    args = p.parse_args()
    if not 0 < args.temperature <= 2:
        p.error('temperature must be in (0, 2]')
    if min(args.demo_games, args.bc_epochs, args.rl_games, args.batch_games,
           args.validation_seeds, args.test_seeds) < 1:
        p.error('All training/evaluation counts must be positive')
    ranges = [set(range(args.rl_seed_start, args.rl_seed_start + args.rl_games)),
              set(range(args.validation_seed_start, args.validation_seed_start + args.validation_seeds)),
              set(range(args.test_seed_start, args.test_seed_start + args.test_seeds))]
    if not args.initialize_from:
        ranges.append(set(range(10000, 10000 + args.demo_games)))
    if any(ranges[i] & ranges[j] for i in range(len(ranges)) for j in range(i)):
        p.error('Training, demonstration, validation and test seed ranges must not overlap')
    if any((args.output/name).exists() for name in ('initialized.pth', 'best.pth', 'last.pth', 'report.json')):
        p.error('Result directory already contains weights; choose a new --output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(args.seed)
    config = {**vars(args), 'output': str(args.output), 'engine': ENGINE_VERSION,
              'initialize_from': str(args.initialize_from) if args.initialize_from else None,
              'rule_flags': RULE_FLAGS, 'reward': 'own round win=1, everything else=0',
              'gamma': 1., 'algorithm': 'Monte Carlo round returns, clipped PPO',
              'opponents': 'three fixed BaselineAgent(shanten)', 'threads': 2,
              'demo_seed_start': 10000}
    if args.initialize_from:
        config['demo_games'] = config['bc_epochs'] = 0
    model = (FullPolicyAgent(checkpoint=args.initialize_from).model if args.initialize_from
             else FullGamePolicy(use_local_patterns=args.local_patterns))
    if args.initialize_from and args.local_patterns and not model.use_local_patterns:
        p.error('Checkpoint lacks local-pattern layers; train this architecture from scratch')
    config['local_patterns'] = model.use_local_patterns
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    start = time.time()
    counts = {}
    if not args.initialize_from:
        data, labels, counts = teacher_data(args.demo_games, 10000)
        imitate(model, optimizer, data, labels, args.bc_epochs, rng)
        del data, labels
    save_policy(model, args.output / 'initialized.pth', stage='initialization', seed=args.seed)
    validation_seeds = list(range(args.validation_seed_start,
                                  args.validation_seed_start + args.validation_seeds))
    initial_validation = evaluate(model, validation_seeds)
    print('initial validation:', json.dumps(initial_validation, ensure_ascii=False), flush=True)
    # Select only among RL checkpoints; initialization remains a separate comparator.
    best_rate, best_iteration = -1., None
    optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
    qkv_before = model.block.attention.qkv.weight.detach().clone()
    history, buffer = [], []
    for n in range(args.rl_games):
        records, result, kinds, opportunities = rollout(model, args.rl_seed_start+n, n % 4,
                                                       args.temperature)
        buffer.extend(records)
        row = {'game': n+1, 'seed': args.rl_seed_start+n, 'seat': n%4, 'rounds': result['rounds'],
               'wins': result['wins'][n%4], 'rank': result['ranks'][n%4],
               'decisions': len(records), 'actions': kinds, 'opportunities': opportunities,
               'log_sha256': result['log_sha256'], 'completed': result['completed']}
        history.append(row)
        if (n+1) % args.batch_games == 0 or n+1 == args.rl_games:
            metrics = ppo_update(model, optimizer, buffer, rng, temperature=args.temperature)
            buffer = []
            print(f'PPO games={n+1} metrics={json.dumps(metrics)}', flush=True)
            row['update'] = metrics
            if (n+1) % (args.batch_games * 4) == 0 or n+1 == args.rl_games:
                validation = evaluate(model, validation_seeds)
                row['validation'] = validation
                print(f'validation games={n+1} win_rate={validation["win_rate"]:.4f}', flush=True)
                if validation['win_rate'] > best_rate:
                    best_rate, best_iteration = validation['win_rate'], n+1
                    save_policy(model, args.output / 'best.pth', stage='PPO',
                                games=n+1, validation_win_rate=best_rate, seed=args.seed)
            (args.output / 'training_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    qkv_delta = float((model.block.attention.qkv.weight.detach() - qkv_before).norm())
    save_policy(model, args.output / 'last.pth', stage='PPO', games=args.rl_games, seed=args.seed)
    test_seeds = list(range(args.test_seed_start, args.test_seed_start+args.test_seeds))
    results = {'config': config, 'demo_actions': counts, 'initial_validation': initial_validation,
               'best_rl_games': best_iteration, 'rl_qkv_weight_change_l2': qkv_delta,
               'training_games_completed': len(history), 'elapsed_seconds': time.time()-start}
    for name, checkpoint in [('initialized', 'initialized.pth'), ('reinforcement', 'best.pth')]:
        loaded = FullPolicyAgent(checkpoint=args.output/checkpoint)
        results[name] = evaluate(loaded.model, test_seeds, args.output/'test_traces'/name)
        print(f'test {name}: {json.dumps(results[name])}', flush=True)
    results['elapsed_seconds'] = time.time()-start
    (args.output/'report.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'complete: {args.output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
