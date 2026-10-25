"""Deterministic physical walls; no arbitrary impossible duplicate tile hands."""
import random
import re

from env_adapter import RED_TILES, tenhou_rule, validate_state
from riichienv import RiichiEnv


def rigged_env(hands=None, draw=None, *, mode='4p-red-single', scores=None,
               honba=0, kyotaku=0, round_wind=0, oya=0, seed=91):
    """Deal specified 13-tile hands to actual seats, with dealer drawing first."""
    pool = set(range(136))
    def take(text):
        tiles = []
        groups = list(re.finditer(r'([0-9]+)([mpsz])', text))
        if ''.join(m.group(0) for m in groups) != text:
            raise ValueError(f'Bad fixture hand: {text}')
        for group in groups:
            digits, suit = group.groups()
            for digit in digits:
                n = int(digit)
                if suit == 'z' and not 1 <= n <= 7:
                    raise ValueError('Invalid honor')
                base = {'m': 0, 'p': 9, 's': 18, 'z': 27}[suit] + ((5 if n == 0 else n) - 1)
                choices = [t for t in sorted(pool) if t//4 == base and
                           ((t in RED_TILES) if n == 0 else (t not in RED_TILES))]
                if not choices:
                    raise ValueError(f'Fixture asks for unavailable tile: {digit}{suit}')
                tile = choices[0]
                tiles.append(tile)
                pool.remove(tile)
        return tiles
    allocated = {pid: take(text) for pid, text in (hands or {}).items()}
    if any(len(hand) != 13 for hand in allocated.values()):
        raise ValueError('Each specified starting hand must have 13 tiles')
    extra = take(draw)[0] if draw else None
    remaining = sorted(pool)
    random.Random(seed).shuffle(remaining)
    for pid in range(4):
        if pid not in allocated:
            allocated[pid] = [remaining.pop() for _ in range(13)]
    if extra is None:
        extra = remaining.pop()
    wall = [None] * 136
    for pid, hand in allocated.items():
        offset = (pid-oya) % 4
        slots = [block*16 + offset*4 + j for block in range(3) for j in range(4)] + [48+offset]
        for index, tile in zip(slots, hand):
            wall[index] = tile
    wall[52] = extra
    for index in range(53, 136):
        wall[index] = remaining.pop()
    if set(wall) != set(range(136)) or remaining:
        raise AssertionError('Fixture must be a 136-tile permutation')
    env = RiichiEnv(game_mode=mode, rule=tenhou_rule(), seed=seed)
    obs = env.reset(wall=wall, scores=scores, honba=honba, kyotaku=kyotaku, round_wind=round_wind, oya=oya)
    validate_state(env, sum(env.scores())+1000*env.riichi_sticks)
    return env, obs


def find_action(obs, kind, tile_type=None):
    from env_adapter import Candidate
    for a in obs.legal_actions():
        spec = Candidate.from_action(a)
        if spec.kind == kind and (tile_type is None or spec.tile//4 == tile_type):
            return a
    raise AssertionError(f'Missing {kind} {tile_type}; actions={obs.legal_actions()}')


def choose_responses(obs, ron_players=()):
    return {pid: find_action(o, 'ron' if pid in ron_players else 'pass')
            for pid, o in obs.items()}


def ron_fixture(players=2, **kwargs):
    hands = {1: '123m456p789s5551z', 2: '456m789p123s6661z'}
    if players == 3:
        hands[3] = '789m123p456s7771z'
    return rigged_env(hands, draw='1z', **kwargs)
