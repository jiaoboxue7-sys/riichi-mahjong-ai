"""Strict Tenhou XML -> physical-wall replay -> observable decision samples.

The unknown portion of each wall is filled with unused tiles for the referee.
The policy receives only player_view(), never the wall or future events.
No logged action is injected into the environment's legal-action list.
"""
from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from env_adapter import Candidate, player_view, tenhou_rule, validate_state
from full_policy import action_features, encode
from riichienv import RiichiEnv


def ints(text):
    return [int(x) for x in text.split(',') if x]


@dataclass(frozen=True)
class Move:
    actor: int
    kind: str
    tile: int | None = None
    consumed: tuple[int, ...] = ()


def decode_meld(who, code):
    """Tenhou N bit fields, returning the actual consumed physical tile IDs.

    Encoding cross-checked with MahjongRepository/tenhou-python-bot decoder.py.
    """
    origin = (who + (code & 3)) % 4
    if code & 4:
        sequence, called = divmod(code >> 10, 3)
        start = sequence//7*9 + sequence % 7
        tiles = tuple(4*(start+i) + ((code >> (3+2*i)) & 3) for i in range(3))
        return Move(who, 'chi', tiles[called], tuple(t for i, t in enumerate(tiles) if i != called))
    if code & 24:
        excluded = (code >> 5) & 3
        tile_type, called = divmod(code >> 9, 3)
        three = tuple(4*tile_type+i for i in range(4) if i != excluded)
        if code & 8:
            return Move(who, 'pon', three[called], tuple(t for i, t in enumerate(three) if i != called))
        return Move(who, 'kakan', 4*tile_type+excluded, three)
    if code & 32:
        raise ValueError('North extraction is not a four-player action')
    tile_type, called = divmod(code >> 8, 4)
    four = tuple(4*tile_type+i for i in range(4))
    if origin == who:
        return Move(who, 'ankan', four[0], four)
    return Move(who, 'daiminkan', four[called], tuple(t for i, t in enumerate(four) if i != called))


def split_rounds(xml):
    root = ET.fromstring(xml)
    go = int(root.find('GO').attrib['type'])
    if not go & 8 or go & (16 | 2 | 4):
        raise ValueError(f'Wrong rules: GO.type={go}')
    if not any('owari' in e.attrib for e in root):
        raise ValueError('Incomplete match: missing owari')
    rounds, current = [], None
    for event in root:
        if event.tag == 'INIT':
            if current:
                rounds.append(current)
            current = [event]
        elif current is not None:
            current.append(event)
    if current:
        rounds.append(current)
    if not rounds:
        raise ValueError('No rounds')
    return rounds


def prepare_round(events):
    init = events[0].attrib
    seed, oya = ints(init['seed']), int(init['oya'])
    hands = [ints(init[f'hai{pid}']) for pid in range(4)]
    if any(len(h) != 13 for h in hands):
        raise ValueError('Expected four 13-tile starting hands')
    wall, assigned = [None]*136, {}

    def assign(position, tile):
        if not 0 <= tile < 136:
            raise ValueError('Invalid physical tile ID')
        if wall[position] is not None:
            if wall[position] != tile:
                raise ValueError('Contradictory physical wall slot')
            return
        if tile in assigned:
            raise ValueError(f'Tile {tile} reused at wall positions {assigned[tile]} and {position}')
        wall[position] = tile
        assigned[tile] = position

    for pid, hand in enumerate(hands):
        offset = (pid-oya) % 4
        slots = [block*16+offset*4+j for block in range(3) for j in range(4)] + [48+offset]
        for slot, tile in zip(slots, hand):
            assign(slot, tile)
    assign(131, seed[5])
    actions, draws, doras = [], [], [seed[5]]
    live, rinshan, pending_kan, last_drawer = 52, 0, False, oya
    endings = []
    for event in events[1:]:
        tag, a = event.tag, event.attrib
        if re.fullmatch(r'[TUVW]\d+', tag):
            pid, tile = 'TUVW'.index(tag[0]), int(tag[1:])
            if pending_kan:
                if rinshan >= 4:
                    raise ValueError('More than four rinshan draws')
                assign(135-rinshan, tile)
                rinshan += 1
                pending_kan = False
            else:
                if live >= 122:
                    raise ValueError('More live draws than the wall permits')
                assign(live, tile)
                live += 1
            draws.append((pid, tile))
            last_drawer = pid
        elif re.fullmatch(r'[DEFG]\d+', tag):
            actions.append(Move('DEFG'.index(tag[0]), 'discard', int(tag[1:])))
        elif tag == 'REACH' and a['step'] == '1':
            actions.append(Move(int(a['who']), 'riichi'))
        elif tag == 'N':
            move = decode_meld(int(a['who']), int(a['m']))
            actions.append(move)
            if move.kind in ('daiminkan', 'ankan', 'kakan'):
                pending_kan = True
        elif tag == 'DORA':
            tile = int(a['hai'])
            assign(131-2*len(doras), tile)
            doras.append(tile)
        elif tag == 'AGARI':
            winner, target = int(a['who']), int(a['fromWho'])
            actions.append(Move(winner, 'tsumo' if winner == target else 'ron', int(a['machi'])))
            for j, tile in enumerate(ints(a.get('doraHai', ''))):
                assign(131-2*j, tile)
            for j, tile in enumerate(ints(a.get('doraHaiUra', ''))):
                assign(130-2*j, tile)
            endings.append(event)
        elif tag == 'RYUUKYOKU':
            if a.get('type') == 'yao9':
                actions.append(Move(last_drawer, 'kyushu_kyuhai'))
            elif a.get('type') == 'ron3':
                actions.append(Move(-1, 'triple_ron'))
            endings.append(event)
    if not endings or not draws:
        raise ValueError('Missing round outcome or opening draw')
    unused = iter(sorted(set(range(136))-set(assigned)))
    wall = [next(unused) if tile is None else tile for tile in wall]
    if len(set(wall)) != 136:
        raise AssertionError('Reconstructed wall is not a permutation')
    scores = [x*100 for x in ints(init['ten'])]
    return {'wall': wall, 'moves': actions, 'draws': draws, 'doras': doras,
            'scores': scores, 'honba': seed[1], 'kyotaku': seed[2],
            'round_wind': seed[0]//4, 'oya': oya, 'endings': endings}


def matches(candidate, move):
    if candidate.kind != move.kind:
        return False
    if move.kind in ('discard', 'chi', 'pon', 'daiminkan', 'kakan') and candidate.tile != move.tile:
        return False
    if move.kind in ('chi', 'pon', 'daiminkan', 'ankan', 'kakan'):
        return sorted(candidate.consume_tiles) == sorted(move.consumed)
    return True


def expected_scores(endings):
    scores, deltas = [], []
    for event in endings:
        values = ints(event.attrib['sc'])
        if len(values) != 8:
            raise ValueError('Bad end-of-round score data')
        scores.append(np.asarray(values[::2])*100)
        deltas.append(np.asarray(values[1::2])*100)
    if all(np.array_equal(x, scores[0]) for x in scores):
        return (scores[0]+np.sum(deltas, axis=0)).tolist()
    return (scores[-1]+deltas[-1]).tolist()


def replay_round(events, sample_encoder=encode, sample_observer=None):
    info = prepare_round(events)
    env = RiichiEnv(game_mode='4p-red-single', rule=tenhou_rule(), seed=0)
    observations = env.reset(**{k: info[k] for k in
                               ('wall', 'scores', 'honba', 'kyotaku', 'round_wind', 'oya')})
    total = sum(info['scores'])+info['kyotaku']*1000
    samples, labels, kinds = [], [], []
    cursor, steps, suppressed = 0, 0, 0
    while not env.done():
        if steps >= 1200 or not observations:
            raise ValueError('Replay stalled')
        views = {pid: player_view(obs) for pid, obs in observations.items()}
        choices = {}
        next_move = info['moves'][cursor] if cursor < len(info['moves']) else None
        interrupted = False
        if next_move is not None and next_move.kind == 'triple_ron':
            for pid, view in views.items():
                found = [i for i, c in enumerate(view.candidates) if c.kind == 'ron']
                if found:
                    choices[pid] = found[0]
            if len(choices) != 3:
                raise ValueError('Triple ron not legal for all three recorded responders')
            cursor += 1
            interrupted = True
        else:
            while cursor < len(info['moves']):
                move = info['moves'][cursor]
                if move.actor not in views or move.actor in choices:
                    break
                found = [i for i, c in enumerate(views[move.actor].candidates) if matches(c, move)]
                if not found:
                    # The next logged action can belong to this responder's
                    # later turn. Their current reaction is an unlogged PASS.
                    if any(c.kind == 'pass' for c in views[move.actor].candidates):
                        break
                    raise ValueError(f'Observed action not independently legal: {move}; '
                                     f'legal={views[move.actor].candidates}')
                choices[move.actor] = found[0]
                cursor += 1
                if move.kind in ('chi', 'pon', 'daiminkan', 'ron'):
                    interrupted = True
                if move.kind != 'ron':
                    break
        for pid, view in views.items():
            is_explicit = pid in choices
            if not is_explicit:
                passes = [i for i, c in enumerate(view.candidates) if c.kind == 'pass']
                if not passes:
                    raise ValueError(f'Cannot align replay at move {cursor}: next={next_move}, seat={pid}')
                choices[pid] = passes[0]
            # Referee resolves priority. Unchosen response actions are unknown
            # when a call/ron interrupted the window; never teach them as passes.
            if interrupted and not is_explicit:
                suppressed += 1
                continue
            if next_move is not None and next_move.kind == 'triple_ron':
                continue  # XML only gives the abortive outcome, not individual intents.
            x = sample_encoder(view)
            if len(x.indices) > 1:
                chosen = view.candidates[choices[pid]]
                target = action_features(chosen, view.drawn_tile)
                label = next(i for i, f in enumerate(x.actions) if np.array_equal(f[:len(target)], target))
                if sample_observer is not None:
                    sample_observer(env,view,x,label,chosen.kind)
                samples.append(x)
                labels.append(label)
                kinds.append(chosen.kind)
        actions = {pid: observations[pid].legal_actions()[index] for pid, index in choices.items()}
        observations = env.step(actions)
        validate_state(env, total)
        steps += 1
    if cursor != len(info['moves']):
        raise ValueError(f'Environment ended before observed actions: {cursor}/{len(info["moves"])}')
    expected = expected_scores(info['endings'])
    if list(env.scores()) != expected:
        raise ValueError(f'Score mismatch: engine={list(env.scores())}, XML={expected}')
    # Normalized public event paths must reproduce draws and every dora reveal.
    from riichienv.convert import tid_to_mjai
    draws = [(e['actor'], e['pai']) for e in env.mjai_log if e['type'] == 'tsumo']
    if draws != [(pid, tid_to_mjai(t)) for pid, t in info['draws']]:
        raise ValueError('Actual draw sequence mismatch')
    actual_dora = [e['dora_marker'] for e in env.mjai_log if e['type'] in ('start_kyoku', 'dora')]
    if actual_dora != [tid_to_mjai(t) for t in info['doras']]:
        raise ValueError('Dora reveal sequence mismatch')
    return samples, labels, kinds, {'steps': steps, 'suppressed_ambiguous_passes': suppressed,
                                   'scores': expected, 'riichi_sticks': env.riichi_sticks}


def replay_game(path, sample_encoder=encode, sample_observer=None):
    samples, labels, kinds, audit = [], [], [], []
    xml = Path(path).read_bytes()
    rounds = split_rounds(xml)
    first = rounds[0][0].attrib
    if ints(first['seed'])[:3] != [0, 0, 0] or ints(first['ten']) != [250]*4:
        raise ValueError('Match does not begin at East 1, 25000 points, no deposits')
    for index, events in enumerate(rounds):
        if audit:
            init = events[0].attrib
            if [s*100 for s in ints(init['ten'])] != audit[-1]['scores']:
                raise ValueError('Score continuity between rounds failed')
            if ints(init['seed'])[2] != audit[-1]['riichi_sticks']:
                raise ValueError('Riichi deposit continuity between rounds failed')
        try:
            x, y, k, record = replay_round(events, sample_encoder,sample_observer)
        except Exception as exc:
            raise ValueError(f'round {index+1}: {exc}') from exc
        samples.extend(x)
        labels.extend(y)
        kinds.extend(k)
        audit.append(record)
    final_scores = list(audit[-1]['scores'])
    # Single-round simulation leaves unclaimed deposits in the pot. Tenhou
    # awards these to the top player at match end, with initial-seat tie-break.
    top = max(range(4), key=lambda p: (final_scores[p], -p))
    final_scores[top] += audit[-1]['riichi_sticks']*1000
    final = [e for e in ET.fromstring(xml) if 'owari' in e.attrib][-1]
    recorded = [round(float(s)*100) for s in final.attrib['owari'].split(',')[::2]]
    if final_scores != recorded or sum(recorded) != 100000:
        raise ValueError(f'Final match scores differ: engine={final_scores}, owari={recorded}')
    return samples, labels, kinds, audit
