"""Replay V6 benchmark and describe decision context at deal-ins."""
from collections import Counter
import json
from pathlib import Path

from env_adapter import MatchAdapter
from play_match import match_result
from riichienv import calculate_shanten
from riichienv.convert import tid_to_mjai

ROOT = Path('diagnostics/v6_vs_3mortal_16seeds')


def main():
    report = json.loads((ROOT / 'report.json').read_text(encoding='utf8'))
    totals, cases = Counter(), []
    for row in report['games']:
        seed, seat = row['seed'], row['seat']
        record = json.loads((ROOT / f'v6_{seed}_{seat}.json').read_text(encoding='utf8'))
        game = MatchAdapter(seed)
        round_index = sum(event['type'] == 'start_kyoku' for event in game.env.mjai_log)
        pending = None
        for batch in record['actions']:
            views = game.views()
            choices = {p: next(i for i, c in enumerate(view.candidates) if c.key() == batch[str(p)])
                       for p, view in views.items()}
            before = len(game.env.mjai_log)
            snapshot = None
            if seat in views:
                v = views[seat]
                c = v.candidates[choices[seat]]
                if c.kind == 'discard':
                    riichi = [p for p in range(4) if p != seat and v.riichi_declared[p]]
                    safe = [a for a in v.candidates if a.kind == 'discard' and
                            all(a.tile // 4 in {t // 4 for t in v.discards[p]} for p in riichi)] if riichi else []
                    hand = list(v.hand); hand.remove(c.tile)
                    snapshot = dict(seed=seed, seat=seat, round=round_index, tile=tid_to_mjai(c.tile),
                        hand=[tid_to_mjai(t) for t in sorted(v.hand)], drawn=None if v.drawn_tile is None else tid_to_mjai(v.drawn_tile),
                        own_riichi=bool(v.riichi_declared[seat]), threats=riichi,
                        safe_all_riichi=[tid_to_mjai(a.tile) for a in safe],
                        chosen_safe_all=any(a.tile == c.tile for a in safe),
                        shanten_after=calculate_shanten(hand),
                        score=list(v.scores), rank=row['rank'],
                        river=[[tid_to_mjai(t) for t in r] for r in v.discards])
                    totals['v6_discard_decisions'] += 1
                    if riichi:
                        totals['discard_against_riichi'] += 1
                        if v.riichi_declared[seat]: totals['discard_against_riichi_already_riichi'] += 1
                        else:
                            totals['discard_against_riichi_not_riichi'] += 1
                            if safe:
                                totals['safe_option_exists_not_riichi'] += 1
                                if snapshot['chosen_safe_all']: totals['chose_safe_option_not_riichi'] += 1
            game.step(choices)
            for e in game.env.mjai_log[before:]:
                typ = e['type']
                if typ == 'start_kyoku': round_index += 1
                if typ == 'reach_accepted' and e.get('actor') == seat: totals['v6_riichi'] += 1
                if typ in ('chi','pon','daiminkan') and e.get('actor') == seat: totals['v6_open_calls'] += 1
                if typ == 'dahai' and e.get('actor') == seat: pending = snapshot
                if typ == 'hora' and e.get('target') == seat and e.get('actor') != seat:
                    totals['deal_in_payments'] += 1
                    if pending is None:
                        totals['non_discard_or_unmatched'] += 1
                        continue
                    case = dict(pending, winner=e['actor'], loss=-e['deltas'][seat],
                                winner_riichi=bool(e['actor'] in pending['threats']))
                    cases.append(case)
                    totals['winner_riichi'] += case['winner_riichi']
                    totals['threat_present'] += bool(case['threats'])
                    totals['own_riichi'] += case['own_riichi']
                    if case['threats'] and not case['own_riichi']:
                        totals['against_riichi_not_riichi_dealins'] += 1
                        if case['safe_all_riichi']: totals['against_riichi_not_riichi_safe_available'] += 1
                if typ == 'end_kyoku': pending = None
        if match_result(game) != record['result']:
            raise AssertionError('Replay mismatch')
    out = {'matches':len(report['games']), 'rounds':sum(r['rounds'] for r in report['games']),
           'totals':dict(totals), 'cases':cases,
           'notes':['Safe option means tile in every riichi opponent river; conservative lower bound.',
                    'Deal-in payment events can exceed deal-in rounds on multiple ron.',
                    'Shape-only shanten ignores yaku/furiten, and is not expected value.']}
    (ROOT/'analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'totals':out['totals'], 'examples':sorted(cases,key=lambda c:c['loss'],reverse=True)[:5]},ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
