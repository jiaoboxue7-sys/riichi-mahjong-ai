"""Reconstruct a saved match and audit the policy using only its own/public view."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import torch

from env_adapter import MatchAdapter, RED_TILES, digest
from full_policy import FullPolicyAgent, collate, encode
from play_match import match_result
from riichienv import calculate_shanten


def tile(t):
    if t is None:
        return None
    q = t // 4
    return (str(q % 9 + 1) + 'mps'[q // 9] + ('r' if t in RED_TILES else '')) if q < 27 else ['E', 'S', 'W', 'N', 'P', 'F', 'C'][q-27]


def shape(hand, view):
    """Shape-only shanten and unseen improving copies, never hidden wall counts."""
    s = calculate_shanten(hand)
    # Called tiles remain in river history; deduplicate physical IDs.
    visible = set(view.hand) | set(view.dora_indicators)
    visible.update(t for r in view.discards for t in r)
    visible.update(t for ms in view.melds for m in ms for t in m)
    counts = Counter(t // 4 for t in visible)
    improves = []
    for q in range(34):
        copies = [q*4+i for i in range(4) if q*4+i not in hand]
        remaining = 4-counts[q]
        if copies and remaining > 0 and calculate_shanten(hand + [copies[0]]) < s:
            improves.append({'tile': tile(q*4+1), 'unseen': remaining})
    return {'shanten': s, 'improving_tiles': improves,
            'unseen_improving_copies': sum(x['unseen'] for x in improves)}


def review(path, checkpoint, seat=0):
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    adapter = MatchAdapter(record['seed'])
    agent = FullPolicyAgent(checkpoint=checkpoint)
    decisions, rounds = [], []
    seen_events = 0
    matching, evaluated = 0, 0
    for step, batch in enumerate(record['actions']):
        events = adapter.env.mjai_log
        for event in events[seen_events:]:
            if event['type'] == 'start_kyoku':
                rounds.append({'round_index': len(rounds), 'start': event, 'events': []})
            if rounds:
                rounds[-1]['events'].append(event)
        seen_events = len(events)
        views = adapter.views()
        choices = {pid: next(i for i,c in enumerate(v.candidates) if c.key() == batch[str(pid)])
                   for pid,v in views.items()}
        if seat in views:
            v = views[seat]
            encoded = encode(v)
            with torch.inference_mode():
                logits, _ = agent.model(*collate([encoded]))
                probs = logits[0].softmax(-1).tolist()
            chosen = choices[seat]
            predicted = encoded.indices[int(logits[0].argmax())]
            evaluated += 1
            matching += v.candidates[predicted].key() == v.candidates[chosen].key()
            candidates = []
            for k, idx in enumerate(encoded.indices):
                a = v.candidates[idx]
                item = {'index': idx, 'kind': a.kind, 'tile': tile(a.tile),
                        'consumed': [tile(t) for t in a.consume_tiles], 'probability': probs[k],
                        'chosen': a.key() == v.candidates[chosen].key()}
                if a.kind == 'discard':
                    after = list(v.hand)
                    after.remove(a.tile)
                    item.update(shape(after, v))
                    item['genbutsu_to_riichi_seats'] = [p for p in range(4) if p != seat
                        and v.riichi_declared[p] and a.tile//4 in {t//4 for t in v.discards[p]}]
                    # Tiles discarded by anyone after a player's riichi are also
                    # safe to that player (permanent river furiten or pass furiten).
                    accepted = set()
                    safe = {p:set() for p in range(4)}
                    for event in rounds[-1]['events']:
                        if event['type'] == 'reach_accepted':
                            accepted.add(event['actor'])
                        if event['type'] == 'dahai':
                            for p in accepted:
                                safe[p].add(event['pai'].replace('r',''))
                    item['post_riichi_passed_safe_seats'] = [p for p in accepted if p != seat
                        and tile(a.tile).replace('r','') in safe[p]]
                candidates.append(item)
            d = {'step': step, 'round_index': len(rounds)-1, 'event_offset': len(events),
                 'own_turn': len(v.discards[seat])+1, 'view': asdict(v),
                 'hand': [tile(t) for t in sorted(v.hand)], 'drawn_tile': tile(v.drawn_tile),
                 'rivers': [[tile(t) for t in r] for r in v.discards],
                 'melds': [[[tile(t) for t in m] for m in ms] for ms in v.melds],
                 'chosen': next(x for x in candidates if x['chosen']),
                 'candidates': sorted(candidates, key=lambda x: -x['probability'])}
            decisions.append(d)
        adapter.step(choices)
    for event in adapter.env.mjai_log[seen_events:]:
        rounds[-1]['events'].append(event)
    assert match_result(adapter) == record['result']
    assert digest(adapter.env.mjai_log) == record['result']['log_sha256']
    return {'seed': record['seed'], 'seat': seat, 'checkpoint': str(checkpoint),
            'checkpoint_sha256': __import__('hashlib').sha256(Path(checkpoint).read_bytes()).hexdigest(),
            'exact_replay_verified': True, 'model_action_matches': matching,
            'model_decisions': evaluated, 'result': record['result'],
            'rounds': rounds, 'decisions': decisions,
            'notes': ['Probabilities are action preferences, not win probabilities.',
                      'Shape/ukeire ignores yaku and furiten; unseen copies need not be live wall tiles.',
                      'Stored view contains only own/public facts; events contain omniscient audit information.']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--match', type=Path, default=Path('tenhou_imitation_results/example_match.json'))
    p.add_argument('--checkpoint', type=Path, default=Path('tenhou_imitation_results/best.pth'))
    p.add_argument('--seat', type=int, default=0)
    p.add_argument('--output', type=Path, default=Path('tenhou_imitation_results/review_seed60102.json'))
    args = p.parse_args()
    torch.set_num_threads(2)
    result = review(args.match, args.checkpoint, args.seat)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('decisions','rounds')}, indent=2))
