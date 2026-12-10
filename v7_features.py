"""Strict zero-leakage v7 observable feature & causal event-stream encoder.

Consumes ONLY a restricted DecisionView (own concealed hand + public board +
whitelisted public_events). Never accesses RiichiEnv, hidden opponent hands,
wall contents, or future events.

Online inference and offline Tenhou replay training both share the exact same
encoding functions so there is zero train/eval representation skew.
"""
from dataclasses import dataclass
import numpy as np

from env_adapter import RED_TILES
from v6_public_context import GLOBAL_SIZE as V6_GLOBAL_SIZE, TILE_CHANNELS as V6_TILE_CHANNELS, encode_public

V7_SCHEMA = 'v7-causal-event-stream-v1'
TILE_CHANNELS = V6_TILE_CHANNELS + 3  # 24: 21 v6 public + genbutsu + suji + riichi_decl
GLOBAL_SIZE = V6_GLOBAL_SIZE          # 46
ACTION_SIZE = 85                      # raw v1 actions (upgraded to 86 inside model/loader)
MAX_EVENTS = 96
EVENT_DIM = 7

# Public event kinds kept in the causal stream (tsumo omitted: carries no hidden
# tile identity for opponents and is strictly redundant with the subsequent action).
EVENT_KIND_MAP = {
    'start_kyoku': 1,
    'dahai': 2,
    'reach': 3,
    'reach_accepted': 4,
    'chi': 5,
    'pon': 6,
    'daiminkan': 7,
    'ankan': 8,
    'kakan': 9,
    'dora': 10,
}
NUM_EVENT_KINDS = 11  # 0 = PAD, 1..10 = above

_MJAI_TO_TID_BASE = {}
for _suit_idx, _suit in enumerate(('m', 'p', 's')):
    for _n in range(1, 10):
        _MJAI_TO_TID_BASE[f'{_n}{_suit}'] = _suit_idx * 9 + (_n - 1)
    _MJAI_TO_TID_BASE[f'5{_suit}r'] = _suit_idx * 9 + 4
for _z_idx, _name in enumerate(('E', 'S', 'W', 'N', 'P', 'F', 'C')):
    _MJAI_TO_TID_BASE[_name] = 27 + _z_idx
_RED_MJAI = frozenset(('5mr', '5pr', '5sr'))


def parse_public_pai(pai):
    """Parse a public MJAI tile string or physical int ID into (tile_type, is_red)."""
    if pai is None:
        return 34, 0
    if isinstance(pai, (int, np.integer)):
        tid = int(pai)
        if not 0 <= tid < 136:
            raise ValueError(f'Invalid physical tile ID: {tid}')
        return tid // 4, int(tid in RED_TILES)
    if isinstance(pai, str):
        tt = _MJAI_TO_TID_BASE.get(pai)
        if tt is None:
            raise ValueError(f'Unknown MJAI tile string: {pai!r}')
        return tt, int(pai in _RED_MJAI)
    raise ValueError(f'Unsupported pai type: {type(pai)}')


def encode_public_events_abs(public_events):
    """Encode DecisionView.public_events into (E, 7) uint8 using absolute seat IDs.

    Columns:
      0: event_kind   (1..10; 0 reserved for PAD)
      1: abs_actor    (0..3, 4 = none)
      2: tile_type    (0..33, 34 = none)
      3: is_red       (0/1)
      4: is_tsumogiri (0/1; Tedashi=0 vs Tsumogiri=1)
      5: abs_target   (0..3, 4 = none)
      6: turn_bucket  (0..31; coarse discard progression counter // 3)
    """
    rows = []
    discard_count = 0
    for ev in public_events:
        kind_name, actor, pai, tsumogiri, target, _consumed = ev
        kind_id = EVENT_KIND_MAP.get(kind_name)
        if kind_id is None:
            continue
        tt, is_red = parse_public_pai(pai)
        abs_actor = int(actor) if actor is not None and 0 <= int(actor) < 4 else 4
        abs_target = int(target) if target is not None and 0 <= int(target) < 4 else 4
        turn_bucket = min(31, discard_count // 3)
        rows.append((
            kind_id,
            abs_actor,
            tt,
            is_red,
            int(bool(tsumogiri)) if kind_id == 2 else 0,
            abs_target,
            turn_bucket,
        ))
        if kind_id == 2:
            discard_count += 1
    if not rows:
        return np.zeros((0, EVENT_DIM), dtype=np.uint8)
    return np.asarray(rows, dtype=np.uint8)


def relativize_events(abs_events, player_id, max_events=MAX_EVENTS):
    """Convert absolute-seat (E, 7) uint8 events to relative-seat padded (max_events, 7) uint8
    and a boolean valid mask (max_events,).
    """
    if len(abs_events) > max_events:
        # Keep start_kyoku (index 0 if present) + most recent max_events-1 events
        if abs_events[0, 0] == 1:
            sliced = np.concatenate((abs_events[:1], abs_events[-(max_events - 1):]), axis=0)
        else:
            sliced = abs_events[-max_events:]
    else:
        sliced = abs_events
    out = np.zeros((max_events, EVENT_DIM), dtype=np.uint8)
    mask = np.zeros((max_events,), dtype=bool)
    n = len(sliced)
    if n == 0:
        return out, mask
    out[:n] = sliced
    # Relativize actor (col 1) and target (col 5) where value in 0..3
    for col in (1, 5):
        valid_seat = out[:n, col] < 4
        out[:n, col] = np.where(valid_seat, (out[:n, col].astype(np.int16) - int(player_id)) % 4, 4).astype(np.uint8)
    mask[:n] = True
    return out, mask


def defense_spatial_channels(view, abs_events):
    """Compute 3 strictly public defense/reading spatial channels (34, 3):
      0: genbutsu_all_riichi (1.0 if guaranteed safe vs every riichi opponent via
         their river or any discard after their riichi declaration)
      1: suji_frac_riichi    (fraction of riichi opponents for whom tile is suji safe)
      2: riichi_decl_tile    (1.0 if any opponent's riichi declaration discard was this tile type)
    """
    extra = np.zeros((34, 3), dtype=np.float32)
    pid = view.player_id
    riichi_opps = [p for p in range(4) if p != pid and view.riichi_declared[p]]

    # Scan public events to find each opponent's riichi declaration tile and post-riichi discards
    riichi_pending = [False] * 4
    riichi_started = [False] * 4
    safe_sets = [set(t // 4 for t in view.discards[p]) for p in range(4)]

    for row in abs_events:
        kind_id, actor, tt = int(row[0]), int(row[1]), int(row[2])
        if kind_id == 3 and 0 <= actor < 4:  # reach
            riichi_pending[actor] = True
        elif kind_id == 2 and 0 <= actor < 4 and 0 <= tt < 34:  # dahai
            if riichi_pending[actor]:
                riichi_pending[actor] = False
                riichi_started[actor] = True
                if actor != pid:
                    extra[tt, 2] = 1.0
            for p in range(4):
                if riichi_started[p]:
                    safe_sets[p].add(tt)

    if not riichi_opps:
        return extra

    # Genbutsu against ALL riichi opponents
    common_safe = set.intersection(*(safe_sets[p] for p in riichi_opps))
    for tt in common_safe:
        extra[tt, 0] = 1.0

    # Suji fraction across riichi opponents
    inv_n = 1.0 / len(riichi_opps)
    for p in riichi_opps:
        s = safe_sets[p]
        for suit in range(3):
            base = suit * 9
            for rank in range(9):  # 0..8 corresponds to 1..9
                tt = base + rank
                is_suji = False
                if rank <= 2:
                    is_suji = (base + rank + 3) in s
                elif rank >= 6:
                    is_suji = (base + rank - 3) in s
                else:
                    is_suji = ((base + rank - 3) in s) and ((base + rank + 3) in s)
                if is_suji:
                    extra[tt, 1] += inv_n
    return extra


@dataclass
class V7Encoded:
    tiles: np.ndarray        # (34, 24) float32
    global_state: np.ndarray # (46,) float32
    events: np.ndarray       # (MAX_EVENTS, 7) uint8 (relative seats)
    event_mask: np.ndarray   # (MAX_EVENTS,) bool
    actions: np.ndarray      # (N, 85) float32
    indices: tuple[int, ...]
    abs_events: np.ndarray   # (E, 7) uint8 (absolute seats, for compact shard deduplication)
    player_id: int


def encode_v7(view, full_public_events=None):
    """Encode a restricted DecisionView into V7Encoded with strict zero leakage.

    When full_public_events (from env_adapter.public_history) is provided, uses
    the complete round public history from start_kyoku; otherwise falls back to
    view.public_events.
    """
    base = encode_public(view)
    raw_events = view.public_events if full_public_events is None else full_public_events
    abs_events = encode_public_events_abs(raw_events)
    rel_events, event_mask = relativize_events(abs_events, view.player_id, MAX_EVENTS)
    extra_spatial = defense_spatial_channels(view, abs_events)
    tiles = np.concatenate((base.tiles, extra_spatial), axis=-1).astype(np.float32, copy=False)
    return V7Encoded(
        tiles=tiles,
        global_state=base.global_state.astype(np.float32, copy=False),
        events=rel_events,
        event_mask=event_mask,
        actions=base.actions.astype(np.float32, copy=False),
        indices=base.indices,
        abs_events=abs_events,
        player_id=int(view.player_id),
    )
