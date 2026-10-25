"""Run, audit, save and deterministically replay an actual complete half-game."""
import argparse
from collections import Counter
import json
from pathlib import Path

from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS, digest
from match_agents import BaselineAgent


def match_result(adapter):
    e = adapter.env
    if not e.done():
        raise RuntimeError('Partial match cannot be reported as completed')
    log = e.mjai_log
    if not log or log[-1]['type'] != 'end_game':
        raise AssertionError('Missing terminal end_game event')
    ranks = list(e.ranks())
    if sorted(ranks) != [1, 2, 3, 4]:
        raise AssertionError('Ranks must be a permutation of 1..4')
    if e.riichi_sticks != 0 or sum(e.scores()) != adapter.total_points:
        raise AssertionError('Terminal half-game must award all remaining deposits')
    order = sorted(range(4), key=lambda pid: (-e.scores()[pid], pid))
    if ranks != [order.index(pid)+1 for pid in range(4)]:
        raise AssertionError('Terminal ranks disagree with score and initial-seat tie-break')
    rounds = sum(x['type'] == 'start_kyoku' for x in log)
    wins = [0] * 4
    deal_ins = [0] * 4
    for event in log:
        if event['type'] == 'hora':
            wins[event['actor']] += 1
            if event['target'] != event['actor']:
                deal_ins[event['target']] += 1  # Counts win payments; doubles count twice.
    # Deal-in rate counts rounds, rather than each payment of a double ron.
    deal_in_rounds = [0] * 4
    targets = set()
    for event in log:
        if event['type'] == 'hora' and event['actor'] != event['target']:
            targets.add(event['target'])
        if event['type'] == 'end_kyoku':
            for pid in targets:
                deal_in_rounds[pid] += 1
            targets.clear()
    return {'completed': True, 'steps': adapter.steps, 'rounds': rounds,
            'scores': list(e.scores()), 'ranks': ranks, 'wins': wins,
            'deal_in_rounds': deal_in_rounds, 'deal_in_payments': deal_ins,
            'event_counts': dict(Counter(x['type'] for x in log)),
            'log_sha256': digest(log), 'state_sha256': adapter.fingerprint()}


def run_match(seed, agents=None, output=None, max_steps=20000):
    if max_steps < 1:
        raise ValueError('max_steps must be positive')
    agents = agents or {p: BaselineAgent('shanten', seed+p) for p in range(4)}
    if set(agents) != set(range(4)):
        raise ValueError('Provide exactly four agents')
    adapter = MatchAdapter(seed)
    record = {'format_version': 1, 'engine': f'riichienv=={ENGINE_VERSION}',
              'mode': '4p-red-half', 'rule_flags': RULE_FLAGS, 'seed': seed,
              'actions': [], 'completed': False}
    try:
        while not adapter.env.done():
            if adapter.steps >= max_steps:
                raise RuntimeError(f'Match exceeded {max_steps} steps; not a completed match')
            views = adapter.views()
            choices = {pid: agents[pid].choose(view) for pid, view in views.items()}
            # Record valid choices only; adapter rejects invalid response batches.
            serialized = {}
            for pid, index in choices.items():
                if type(index) is not int or not 0 <= index < len(views[pid].candidates):
                    raise ValueError(f'Agent {pid} returned illegal index {index}')
                serialized[str(pid)] = views[pid].candidates[index].key()
            adapter.step(choices)
            record['actions'].append(serialized)
        record['result'] = match_result(adapter)
        record['completed'] = True
    except Exception as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # Omniscient logs are audit artifacts only; never passed to an agent.
        record['mjai_events'] = adapter.env.mjai_log
        if output is not None:
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


def replay_match(path):
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    if not record.get('completed'):
        raise ValueError('Saved match is incomplete')
    if record['engine'] != f'riichienv=={ENGINE_VERSION}' or record['rule_flags'] != RULE_FLAGS or record['mode'] != '4p-red-half':
        raise ValueError('Replay engine or rule configuration mismatch')
    adapter = MatchAdapter(record['seed'])
    for step, batch in enumerate(record['actions']):
        if adapter.env.done():
            raise ValueError(f'Replay has actions after terminal state at step {step}')
        views = adapter.views()
        if set(map(int, batch)) != set(views):
            raise ValueError(f'Active players differ at step {step}')
        choices = {}
        for pid, view in views.items():
            candidates = [i for i, c in enumerate(view.candidates) if c.key() == batch[str(pid)]]
            if not candidates:
                raise ValueError(f'Action unavailable at step {step}, player {pid}')
            choices[pid] = candidates[0]
        adapter.step(choices)
    result = match_result(adapter)
    if result != record['result'] or digest(adapter.env.mjai_log) != digest(record['mjai_events']):
        raise AssertionError('Replay result differs from saved match')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--policy', choices=['shanten', 'random', 'tsumogiri'], default='shanten')
    p.add_argument('--output', type=Path, default=Path('match_results/match_seed42.json'))
    p.add_argument('--replay', type=Path)
    args = p.parse_args()
    if args.replay:
        result = replay_match(args.replay)
    else:
        agents = {pid: BaselineAgent(args.policy, args.seed+pid) for pid in range(4)}
        result = run_match(args.seed, agents, args.output)['result']
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
