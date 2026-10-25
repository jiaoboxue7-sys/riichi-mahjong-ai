"""Pinned RiichiEnv adapter with a restricted player view and audit checks.

The environment is a research backend, not an independently certified Tenhou
implementation. Rulebook U1-U10 remain open until their cases are verified.
"""
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LOCAL_DEPS = ROOT / '.test_deps'
if LOCAL_DEPS.is_dir():
    sys.path.insert(0, str(LOCAL_DEPS))
try:
    from riichienv import ActionType, GameRule, RiichiEnv
except ImportError as exc:
    raise ImportError('Install: python -m pip install --target .test_deps -r requirements-match.txt') from exc

ENGINE_VERSION = '0.4.10'
if version('riichienv') != ENGINE_VERSION:
    raise RuntimeError(f'Tests require riichienv=={ENGINE_VERSION}; found {version("riichienv")}')

RED_TILES = frozenset((16, 52, 88))
ACTION_NAMES = {
    int(getattr(ActionType, name)): name.lower()
    for name in ['DISCARD', 'CHI', 'PON', 'DAIMINKAN', 'RON', 'RIICHI',
                 'TSUMO', 'PASS', 'ANKAN', 'KAKAN', 'KYUSHU_KYUHAI', 'KITA']
}
RULE_FLAGS = {
    'allows_ron_on_ankan_for_kokushi_musou': False,
    'is_kokushi_musou_13machi_double': False,
    'is_suuankou_tanki_double': False,
    'is_junsei_chuurenpoutou_double': False,
    'is_daisuushii_double': False,
    'yakuman_pao_is_liability_only': False,
    'sanchaho_is_draw': True,
    'kuikae_forbidden': True,
}


def tenhou_rule():
    rule = GameRule.default_tenhou()
    for key, expected in RULE_FLAGS.items():
        if getattr(rule, key) != expected:
            raise RuntimeError(f'Unexpected rule preset: {key}')
    return rule


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Candidate:
    kind: str
    tile: int | None
    consume_tiles: tuple[int, ...]

    @classmethod
    def from_action(cls, action):
        d = action.to_dict()
        return cls(ACTION_NAMES[d['type']], d.get('tile'), tuple(d['consume_tiles']))

    def key(self):
        return digest(asdict(self))


@dataclass(frozen=True)
class DecisionView:
    """Only own concealed tiles and public facts; never holds the environment."""
    player_id: int
    hand: tuple[int, ...]
    counts: tuple[int, ...]
    candidates: tuple[Candidate, ...]
    drawn_tile: int | None
    scores: tuple[int, ...]
    discards: tuple[tuple[int, ...], ...]
    melds: tuple[tuple[tuple[int, ...], ...], ...]
    dora_indicators: tuple[int, ...]
    riichi_declared: tuple[bool, ...]
    oya: int
    round_wind: int
    honba: int
    riichi_sticks: int
    # Open/closed kan is public information and matters for yaku evaluation.
    meld_opened: tuple[tuple[bool, ...], ...] = ()
    public_events: tuple[tuple, ...] = ()
    kyoku_number: int = 1


def public_history(events):
    """Strict whitelist: never keep hands, drawn tiles, ura or result fields."""
    start = max((i for i,e in enumerate(events) if e.get('type')=='start_kyoku'),default=0)
    allowed = {'start_kyoku','tsumo','dahai','reach','reach_accepted','chi','pon',
               'daiminkan','ankan','kakan','dora'}
    result=[]
    for e in events[start:]:
        kind=e.get('type')
        if kind not in allowed:
            continue
        pai = e.get('dora_marker') if kind in ('start_kyoku','dora') else (
            e.get('pai') if kind not in ('tsumo','reach','reach_accepted') else None)
        result.append((kind,e.get('actor',-1),pai,bool(e.get('tsumogiri',False)),
                       e.get('target',-1),tuple(e.get('consumed',()))))
    return tuple(result)


def public_kyoku_number(obs, events):
    """Use persistent public state; returned event lists can omit start_kyoku."""
    index = getattr(obs, 'kyoku_index', None)
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < 4:
        raise ValueError('Missing or invalid public zero-based kyoku_index')
    number = index + 1
    start = next((e for e in reversed(events) if e.get('type') == 'start_kyoku'), None)
    if start is not None and int(start['kyoku']) != number:
        raise ValueError('Public kyoku_index disagrees with start_kyoku')
    return number


def player_view(obs):
    pid = obs.player_id
    if any(obs.hands[other] for other in range(4) if other != pid):
        raise AssertionError('Opponent concealed hand exposed in decision observation')
    hand = tuple(obs.hand)
    counts = [0] * 34
    for tile in hand:
        if not 0 <= tile < 136:
            raise AssertionError('Invalid physical tile ID')
        counts[tile // 4] += 1
    if max(counts) > 4:
        raise AssertionError('More than four tiles of a basic type')
    legal = obs.legal_actions()
    if not legal:
        raise AssertionError('Active player has no legal action')
    events=getattr(obs,'events',())
    return DecisionView(
        pid, hand, tuple(counts), tuple(Candidate.from_action(a) for a in legal),
        # Some response phases can retain the actor's previous draw internally.
        # A player may receive a draw identity only when it is in their own hand.
        obs.drawn_tile if obs.drawn_tile in hand else None,
        tuple(obs.scores), tuple(tuple(d) for d in obs.discards),
        tuple(tuple(tuple(m.tiles) for m in ms) for ms in obs.melds),
        tuple(obs.dora_indicators), tuple(obs.riichi_declared), obs.oya,
        obs.round_wind, obs.honba, obs.riichi_sticks,
        tuple(tuple(m.opened for m in ms) for ms in obs.melds),
        public_history(events),
        public_kyoku_number(obs, events),
    )


def validate_state(env, total_points=100000):
    """Check physical ownership, including historical called-away discards."""
    hands = [t for hand in env.hands for t in hand]
    melds = [t for ms in env.melds for m in ms for t in m.tiles]
    river = [t for ds in env.discards for t in ds]
    primary = hands + list(env.wall) + melds
    if len(primary) != len(set(primary)):
        raise AssertionError('Duplicate physical tile among hands/wall/melds')
    if len(river) != len(set(river)):
        raise AssertionError('Duplicate physical tile in historical rivers')
    # Called tiles remain in their original river as history, and also in a meld.
    overlap = set(river) & set(primary)
    if not overlap <= set(melds):
        raise AssertionError('River overlaps a live hand or wall')
    owned = set(primary) | set(river)
    if owned != set(range(136)):
        raise AssertionError(f'Tile conservation failed: {len(owned)} distinct tiles')
    if not set(env.dora_indicators) <= set(env.wall):
        raise AssertionError('Dora indicator left the dead wall')
    if sum(env.scores()) + 1000 * env.riichi_sticks != total_points:
        raise AssertionError('Points plus riichi deposits are not conserved')
    if env.riichi_sticks < 0:
        raise AssertionError('Negative riichi deposit count')


class MatchAdapter:
    def __init__(self, seed, game_mode='4p-red-half'):
        if game_mode not in ('4p-red-half', '4p-red-single'):
            raise ValueError('Only four-player red-tile half/single modes supported')
        self.env = RiichiEnv(game_mode=game_mode, rule=tenhou_rule(), seed=seed)
        self.observations = self.env.reset()
        self.total_points = sum(self.env.scores()) + self.env.riichi_sticks * 1000
        self.steps = 0
        validate_state(self.env, self.total_points)

    def views(self):
        return {pid: player_view(obs) for pid, obs in self.observations.items()}

    def step(self, choices):
        """Validate the entire response batch before any environment mutation."""
        if self.env.done():
            raise ValueError('Cannot act after game end')
        if set(choices) != set(self.observations):
            raise ValueError('Must submit exactly one choice for every active player')
        actions = {}
        for pid, index in choices.items():
            legal = self.observations[pid].legal_actions()
            if type(index) is not int or not 0 <= index < len(legal):
                raise ValueError(f'Illegal action index for player {pid}: {index}')
            actions[pid] = legal[index]
        self.observations = self.env.step(actions)
        self.steps += 1
        validate_state(self.env, self.total_points)
        if not self.env.done() and not self.observations:
            raise AssertionError('Nonterminal environment stopped requesting decisions')
        return self.views() if not self.env.done() else {}

    def fingerprint(self):
        e = self.env
        return digest({'hands': e.hands, 'wall': e.wall, 'discards': e.discards,
                       'melds': [[list(m.tiles) for m in ms] for ms in e.melds],
                       'scores': e.scores(), 'deposits': e.riichi_sticks,
                       'log': e.mjai_log, 'done': e.done()})
