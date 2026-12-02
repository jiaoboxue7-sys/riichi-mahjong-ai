"""Label-free public context, derived solely from a restricted DecisionView.

Four-player wall conservation: draws = rivers + quads - open melds + extra.
Each open meld transfers one river tile; each quad uses an additional tile.
`extra` is the publicly observable pre-discard extra concealed tile (0 or 1).
No environment, hidden hand, wall contents, label, or future event is accepted.
"""
from numbers import Integral

import numpy as np

SCHEMA = 'v6-public-context-v1'
TILE_CHANNELS, GLOBAL_SIZE = 21, 46
RAW_NAMES = ('kyoku', 'live_wall', 'menzen', 'open_0', 'open_1', 'open_2',
             'open_3', 'ankan_0', 'ankan_1', 'ankan_2', 'ankan_3')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def public_values(view):
    pid = view.player_id
    require(isinstance(pid, Integral) and not isinstance(pid, bool) and 0 <= pid < 4,
            'Invalid public player ID')
    require(isinstance(view.kyoku_number, Integral) and not isinstance(view.kyoku_number, bool)
            and 1 <= view.kyoku_number <= 4, 'Missing or invalid public kyoku')
    require(len(view.discards) == len(view.melds) == len(view.meld_opened) == 4,
            'Complete public rivers/meld/open metadata required')
    opened, closed_quads, quads = [], [], 0
    known = set(view.hand) | set(view.dora_indicators)
    for river, melds, flags in zip(view.discards, view.melds, view.meld_opened):
        require(len(melds) == len(flags) <= 4, 'Meld/open metadata mismatch')
        require(all(isinstance(f, (bool, np.bool_)) for f in flags), 'Meld flags must be boolean')
        opened.append(sum(flags))
        closed_quads.append(0)
        known.update(river)
        for meld, flag in zip(melds, flags):
            require(len(meld) in (3, 4) and len(set(meld)) == len(meld), 'Invalid public meld')
            require(flag or len(meld) == 4, 'A closed meld must be a concealed kan')
            quads += len(meld) == 4
            closed_quads[-1] += not flag
            known.update(meld)
    require(all(isinstance(t, Integral) and not isinstance(t, bool) and 0 <= t < 136 for t in known),
            'Invalid visible physical tile ID')
    require(len(view.hand) == len(set(view.hand)), 'Duplicate own physical tile')
    own_extra = len(view.hand) - (13 - 3 * len(view.melds[pid]))
    require(own_extra in (0, 1), 'Invalid public concealed hand size for decision phase')
    # In ordinary response phases all hands have base size; the actor's extra
    # tile is visible through its own hand on a draw or after a chi/pon.
    draws = sum(map(len, view.discards)) + quads - sum(opened) + own_extra
    live = 70 - draws
    require(0 <= live <= 70, 'Public live-wall conservation out of range')
    visible = np.bincount([t // 4 for t in known], minlength=34).astype(np.uint8)
    require((visible <= 4).all(), 'More than four visible tiles of a type')
    order = [(pid + i) % 4 for i in range(4)]
    raw = np.array([view.kyoku_number, live, int(opened[pid] == 0),
                    *(opened[p] for p in order), *(closed_quads[p] for p in order)], dtype=np.uint8)
    return visible, raw


def global_extra(raw):
    raw = np.asarray(raw)
    require(raw.ndim == 2 and raw.shape[1] == 11 and raw.dtype.kind in 'iu', 'Invalid raw context shape/type')
    require(((raw[:, 0] >= 1) & (raw[:, 0] <= 4)).all() and (raw[:, 1] <= 70).all()
            and (raw[:, 2] <= 1).all() and (raw[:, 3:] <= 4).all(), 'Invalid raw public context values')
    require((raw[:, 2] == (raw[:, 3] == 0)).all(), 'Menzen/open metadata disagreement')
    result = np.zeros((len(raw), 14), dtype=np.float32)
    result[np.arange(len(raw)), raw[:, 0] - 1] = 1
    result[:, 4] = raw[:, 1] / 70
    result[:, 5] = raw[:, 2]
    result[:, 6:] = raw[:, 3:] / 4
    return result


def encode_public(view):
    """Online/replay encoding. No real action label or referee is accepted."""
    from full_policy import Encoded, encode
    base = encode(view)
    visible, raw = public_values(view)
    return Encoded(np.concatenate((base.tiles, visible[:, None].astype(np.float32) / 4), -1),
                   np.concatenate((base.global_state, global_extra(raw[None])[0])),
                   base.actions, base.indices)
