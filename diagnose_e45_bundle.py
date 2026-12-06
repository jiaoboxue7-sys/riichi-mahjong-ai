"""Read-only E5 diagnostics on saved independent matches.

Branch outcomes use one cloned hidden wall and deterministic shanten agents.
They are conditional examples, not estimates of counterfactual playing strength.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

import e45_followup as follow
from env_adapter import MatchAdapter, player_view
from match_agents import BaselineAgent
from play_match import match_result
from v6_public_context import encode_public, public_values
from v6_public_policy import collate_public
from e_policy import centered, CLIP, fuse

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'diagnostics/e45_u40_followup_v1/confirm'


def branch(env, choices, seat, selected):
    copy = env.clone()
    before = list(copy.scores())
    count = sum(e['type'] == 'end_kyoku' for e in copy.mjai_log)
    agents = {i: BaselineAgent('shanten', 0) for i in range(4)}
    first = dict(choices)
    first[seat] = selected
    obs = {p: copy.get_observation(p) for p in copy.active_players}
    obs = copy.step({p: obs[p].legal_actions()[idx] for p, idx in first.items()})
    steps = 0
    while not copy.done() and sum(e['type'] == 'end_kyoku' for e in copy.mjai_log) == count:
        steps += 1
        if steps > 2000:
            raise RuntimeError('Branch exceeded 2000 steps')
        views = {p: player_view(o) for p, o in obs.items()}
        selected_actions = {p: obs[p].legal_actions()[agents[p].choose(v)] for p, v in views.items()}
        obs = copy.step(selected_actions)
    events = copy.mjai_log
    return {'score_change': copy.scores()[seat] - before[seat],
            'steps': steps, 'completed_rounds': sum(e['type'] == 'end_kyoku' for e in events) - count}


@torch.inference_mode()
def inspect_game(folder, row, model, branch_limit):
    path = folder / row['trace']
    record = follow.e.load(path)
    seat = row['players']['candidate']['seat']
    game = MatchAdapter(record['seed'])
    results, branches = [], []
    for step, saved in enumerate(record['actions']):
        views = game.views()
        choices = {p: next(i for i, c in enumerate(v.candidates) if c.key() == saved[str(p)])
                   for p, v in views.items()}
        if seat in views:
            view = views[seat]
            state = encode_public(view)
            if len(state.indices) > 1:
                b = collate_public([state])
                mixed, w, scores, base = model.components(*b)
                prior = model.prior(b[1])
                fixed = fuse(base, scores, b[-1], prior, model.scale, model.beta)
                dynamic, reference = int(mixed[0].argmax()), int(fixed[0].argmax())
                recorded = next(i for i, k in enumerate(state.indices) if k == choices[seat])
                if dynamic != recorded:
                    raise ValueError(f'Frozen action mismatch at {path} step {step}')
                z = (centered(scores, b[-1]) / model.scale).clamp(-CLIP, CLIP)
                contribution = model.beta * (z * w[:, None]).sum(-1)
                gap_base = float(base[0, dynamic] - base[0, reference])
                gap_gate = float(contribution[0, dynamic] - contribution[0, reference])
                _, raw = public_values(view)
                threat = any(view.riichi_declared[p] for p in range(4) if p != seat)
                rank = sorted(range(4), key=lambda p: (-view.scores[p], p)).index(seat) + 1
                tags = ['all', 'threat' if threat else 'no_threat',
                        'late' if raw[1] <= 18 else 'early_or_middle',
                        'last_place' if rank == 4 else 'not_last']
                changed = dynamic != reference
                results.append({'tags': tags, 'changed': changed, 'base_gap': gap_base,
                                'dynamic_contribution_gap': gap_gate,
                                'weight_abs_max': float((w-prior).abs().max())})
                if changed and len(branches) < branch_limit:
                    if set(views) == {seat}:
                        dynamic_result = branch(game.env, choices, seat, state.indices[dynamic])
                        prior_result = branch(game.env, choices, seat, state.indices[reference])
                        branches.append({'step': step, 'tags': tags, 'dynamic': dynamic_result,
                                         'prior': prior_result, 'score_delta': dynamic_result['score_change'] - prior_result['score_change']})
        game.step(choices)
    if game.env.mjai_log != record['mjai_events'] or match_result(game) != record['result']:
        raise ValueError(f'Full replay mismatch: {path}')
    return {'trace': row['trace'], 'trace_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'decisions': results, 'branches': branches}


def summarize(games):
    buckets = {}
    for game in games:
        for item in game['decisions']:
            for tag in item['tags']:
                d = buckets.setdefault(tag, {'decisions': 0, 'changed': 0})
                d['decisions'] += 1
                d['changed'] += int(item['changed'])
    for d in buckets.values():
        d['change_rate'] = d['changed'] / d['decisions']
    changed = [x for game in games for x in game['decisions'] if x['changed']]
    branches = [b for game in games for b in game['branches']]
    return {'situations': buckets, 'changed_decisions': len(changed),
            'mean_base_gap_when_changed': sum(x['base_gap'] for x in changed)/len(changed) if changed else None,
            'mean_dynamic_contribution_gap_when_changed': sum(x['dynamic_contribution_gap'] for x in changed)/len(changed) if changed else None,
            'branches': len(branches), 'branch_score_deltas': [b['score_delta'] for b in branches],
            'mean_branch_score_delta': sum(b['score_delta'] for b in branches)/len(branches) if branches else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games-per-job', type=int, default=16)
    parser.add_argument('--branches-per-game', type=int, default=2)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.games_per_job <= 2048 or args.branches_per_game < 0:
        parser.error('games-per-job must be 1..2048 and branches-per-game must be nonnegative')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    models, _, manifest = follow.verified_models()
    confirm = follow.e.load(SOURCE/'manifest.json')
    if confirm['models'] != manifest['models'] or follow.e.load(SOURCE/'progress.json')['state'] != 'completed':
        raise ValueError('Confirmation manifest or completion mismatch')
    report = {'config': vars(args) | {'out': str(args.out)}, 'source_sha256': follow.e.sha(SOURCE/'manifest.json'),
              'script_sha256': follow.e.sha(__file__), 'jobs': {},
              'branch_method': 'one cloned recorded hidden wall, deterministic shanten continuation for all players, through end of current round; conditional exploratory result'}
    for name, job in confirm['jobs'].items():
        rows = follow.e.load(SOURCE/name/'report.json')['games']
        # Interleave four-seat blocks and opponent tables by taking consecutive games.
        games = []
        for row in rows[:args.games_per_job]:
            games.append(inspect_game(SOURCE/name, row, models[job['candidate']], args.branches_per_game))
            print(name, len(games), '/', args.games_per_job, flush=True)
        report['jobs'][name] = {'summary': summarize(games), 'games': games}
        follow.e.atomic_json(args.out/'report.partial.json', report)
    follow.e.atomic_json(args.out/'report.json', report)
    print('Completed:', args.out/'report.json', flush=True)


if __name__ == '__main__':
    main()
