"""Zero-leakage native physical-ID RiichiEnv reconstructor from redacted MJAI events.

Unlike RiichiEnv.apply_event() (which maps MJAI strings to duplicate copy-0 IDs
and corrupts pon/kan consume_tiles when stepping forward), this module builds a
valid 136-tile physical permutation strictly from redacted public events (own
starting hand + own draws + public discards/melds/dora) and steps a clean
RiichiEnv forward to the exact current decision state.

Guarantees:
  - Strict zero leakage: consumes ONLY redact(ev, pid) events.
  - Passes env_adapter.validate_state() (136 distinct physical tiles).
  - Native Rust current_claims, melds, hands[pid], and pon/chi/kan/ron stepping.
"""
from collections import Counter
import numpy as np

from env_adapter import RED_TILES, RiichiEnv, tenhou_rule, validate_state
from mortal_bridge import redact
from riichienv import Phase, calculate_shanten
from v7_belief_sampler import _repair_hand_to_tenpai, _waits_for_concealed
from v7_features import parse_public_pai


class _PhysicalPool:
    """Allocates distinct physical tile IDs (0..135) matching (tile_type, is_red)."""
    def __init__(self):
        self.available = []
        for tt in range(34):
            base = 4 * tt
            self.available.append([base, base + 1, base + 2, base + 3])

    def take(self, pai_str):
        tt, is_red = parse_public_pai(pai_str)
        avail = self.available[tt]
        base = 4 * tt
        if is_red:
            if base in avail:
                avail.remove(base)
                return base
        elif tt in (4, 13, 22):
            for c in (base + 1, base + 2, base + 3):
                if c in avail:
                    avail.remove(c)
                    return c
        if avail:
            return avail.pop(0)
        raise ValueError(f'Exhausted physical copies for tile {pai_str!r}')

    def remaining(self):
        out = []
        for avail in self.available:
            out.extend(avail)
        return out


def _round_wind_from_bakaze(bakaze):
    return {'E': 0, 'S': 1, 'W': 2, 'N': 3}[bakaze]


def _match_action_by_type_red(legal, kind_int, pai_str=None, consumed_strs=()):
    want_tile = parse_public_pai(pai_str) if pai_str is not None else None
    want_cons = Counter(parse_public_pai(s) for s in consumed_strs)
    for a in legal:
        d = a.to_dict()
        if d['type'] != kind_int:
            continue
        if want_tile is not None:
            t = d.get('tile')
            if t is None or (t // 4, int(t in RED_TILES)) != want_tile:
                continue
        if consumed_strs:
            got_cons = Counter((t // 4, int(t in RED_TILES)) for t in d['consume_tiles'])
            if got_cons != want_cons:
                continue
        return a
    return None


def _is_legal_tenpai(hand):
    """True iff `hand` (size 13, 10, 7, 4, or 1) has shanten == 0 and >= 1 legal wait."""
    if calculate_shanten(hand) != 0:
        return False
    return bool(_waits_for_concealed(hand, has_melds=(len(hand) != 13)))


def _ensure_tenpai_13(cur_hand, swap_pool, rng):
    """Guarantee a concealed tenpai hand (shanten == 0 with >= 1 legal wait) using only
    tiles from cur_hand U swap_pool, strictly preserving the physical multiset."""
    ones_34 = np.full((34,), 0.25, dtype=np.float64)
    hand = list(cur_hand)
    pool = list(swap_pool)
    for attempt in range(5):
        hand, pool, ok = _repair_hand_to_tenpai(
            hand, pool, set(), (len(cur_hand) != 13), ones_34, ones_34,
            rng if attempt == 0 else np.random.default_rng(1000 + attempt),
            max_swaps=24,
        )
        if ok and _is_legal_tenpai(hand):
            return hand, pool
        # Fresh random restart from combined pool to escape local optima
        combined = hand + pool
        rng_r = np.random.default_rng(2000 + attempt)
        perm = rng_r.permutation(len(combined))
        hand = [combined[i] for i in perm[:len(cur_hand)]]
        pool = [combined[i] for i in perm[len(cur_hand):]]

    # Pigeonhole-guaranteed Chiitoitsu fallback: pick 6 distinct pairs + 1 distinct
    # single tile (wait tile) from combined pool -> ALWAYS exact legal tenpai!
    combined = hand + pool
    by_tt = [[] for _ in range(34)]
    for t in combined:
        by_tt[t // 4].append(t)
    chosen = []
    pair_types = set()
    for tt in range(34):
        if len(pair_types) < 6 and len(by_tt[tt]) >= 2:
            chosen.extend(by_tt[tt][:2])
            del by_tt[tt][:2]
            pair_types.add(tt)
    if len(cur_hand) == 13 and len(pair_types) == 6:
        for tt in range(34):
            if tt not in pair_types and by_tt[tt]:
                chosen.append(by_tt[tt].pop(0))
                break
        if len(chosen) == 13 and _is_legal_tenpai(chosen):
            rest = [t for lst in by_tt for t in lst]
            return chosen, rest

    # General constructive fallback for ANY concealed hand size (13, 10, 7, 4, 1):
    # build exactly (target_len - 1) // 3 melds + 1 tanki single tile -> legal tenpai!
    target_len = len(cur_hand)
    max_meld_tiles = target_len - 1
    by_tt = [[] for _ in range(34)]
    for t in combined:
        by_tt[t // 4].append(t)
    chosen = []
    for tt in range(34):
        while len(chosen) + 3 <= max_meld_tiles and len(by_tt[tt]) >= 3:
            chosen.extend(by_tt[tt][:3])
            del by_tt[tt][:3]
    for suit in range(3):
        base = suit * 9
        for r in range(7):
            while len(chosen) + 3 <= max_meld_tiles and by_tt[base + r] and by_tt[base + r + 1] and by_tt[base + r + 2]:
                chosen.append(by_tt[base + r].pop(0))
                chosen.append(by_tt[base + r + 1].pop(0))
                chosen.append(by_tt[base + r + 2].pop(0))
    # Pick 1 single tile of a type with <3 copies in chosen so tanki wait is strictly legal (<4 copies)
    chosen_counts = Counter(t // 4 for t in chosen)
    for tt in range(34):
        if len(chosen) < target_len and by_tt[tt] and chosen_counts[tt] < 3:
            chosen.append(by_tt[tt].pop(0))
            chosen_counts[tt] += 1
    rest = [t for lst in by_tt for t in lst]
    while len(chosen) < target_len and rest:
        chosen.append(rest.pop(0))
    if not _is_legal_tenpai(chosen):
        chosen, rest, _ = _repair_hand_to_tenpai(
            chosen, rest, set(), (target_len != 13), ones_34, ones_34, rng, max_swaps=24
        )
    return chosen, rest


def build_public_physical_env(mjai_log, pid):
    """Reconstruct a native 136-tile physical RiichiEnv at the current decision
    point using ONLY redact(ev, pid) events from the latest start_kyoku."""
    start_idx = max((i for i, e in enumerate(mjai_log) if e.get('type') == 'start_kyoku'), default=0)
    events = [redact(e, pid) for e in mjai_log[start_idx:]]
    init = events[0]
    if init.get('type') != 'start_kyoku':
        raise ValueError('Missing start_kyoku in mjai_log')

    oya = int(init['oya'])
    honba = int(init['honba'])
    kyotaku = int(init['kyotaku'])
    scores = [int(s) for s in init['scores']]
    round_wind = _round_wind_from_bakaze(init['bakaze'])

    pool = _PhysicalPool()
    wall = [None] * 136

    def assign(slot, tid):
        if wall[slot] is not None:
            raise ValueError(f'Wall slot {slot} already assigned')
        wall[slot] = tid

    # 1. Assign dora indicators (dead wall slots 131, 129, 127, 125, 123)
    dora_count = 0
    assign(131, pool.take(init['dora_marker']))
    dora_count += 1
    for e in events[1:]:
        if e['type'] == 'dora':
            assign(131 - 2 * dora_count, pool.take(e['dora_marker']))
            dora_count += 1

    # 2. Assign own starting hand (exact tiles from redacted start_kyoku)
    def hand_slots_for(seat):
        off = (seat - oya) % 4
        return [blk * 16 + off * 4 + j for blk in range(3) for j in range(4)] + [48 + off]

    own_slots = hand_slots_for(pid)
    for slot, pai_str in zip(own_slots, init['tehais'][pid]):
        assign(slot, pool.take(pai_str))

    # 3. Walk events to map live/rinshan draw slots & assign opponent needed tiles
    # chronologically to slots available AT OR BEFORE the event where they are used.
    opp_free_slots = {p: list(hand_slots_for(p)) for p in range(4) if p != pid}
    live = 52
    rinshan = 0
    pending_kan = False
    last_draw_slot_by_actor = {}
    # Reserve remaining post-round unused slots later; track assigned set
    assigned_wall_end = 52

    def place_for_opp(actor, tid):
        for idx, s in enumerate(opp_free_slots[actor]):
            if wall[s] is None:
                assign(s, tid)
                opp_free_slots[actor].pop(idx)
                return
        raise ValueError(f'No free synthetic slot for opp {actor} before event')

    for e in events[1:]:
        typ = e['type']
        if typ == 'tsumo':
            actor = int(e['actor'])
            if pending_kan:
                slot = 135 - rinshan
                rinshan += 1
                pending_kan = False
            else:
                slot = live
                live += 1
                assigned_wall_end = live
            last_draw_slot_by_actor[actor] = slot
            if actor == pid:
                assign(slot, pool.take(e['pai']))
            else:
                opp_free_slots[actor].append(slot)
        elif typ == 'dahai':
            actor = int(e['actor'])
            if actor != pid:
                tid = pool.take(e['pai'])
                if e.get('tsumogiri') and actor in last_draw_slot_by_actor and wall[last_draw_slot_by_actor[actor]] is None:
                    s = last_draw_slot_by_actor[actor]
                    assign(s, tid)
                    if s in opp_free_slots[actor]:
                        opp_free_slots[actor].remove(s)
                else:
                    place_for_opp(actor, tid)
        elif typ in ('chi', 'pon', 'daiminkan', 'ankan', 'kakan'):
            actor = int(e['actor'])
            if actor != pid:
                if typ == 'kakan':
                    tid = pool.take(e['pai'])
                    if actor in last_draw_slot_by_actor and wall[last_draw_slot_by_actor[actor]] is None:
                        s = last_draw_slot_by_actor[actor]
                        assign(s, tid)
                        if s in opp_free_slots[actor]:
                            opp_free_slots[actor].remove(s)
                    else:
                        place_for_opp(actor, tid)
                elif typ == 'ankan':
                    cons_tids = [pool.take(c_str) for c_str in e.get('consumed', ())]
                    # Under riichi, ankan requires the 4th copy to be the just-drawn tile
                    if cons_tids and actor in last_draw_slot_by_actor and wall[last_draw_slot_by_actor[actor]] is None:
                        s = last_draw_slot_by_actor[actor]
                        assign(s, cons_tids.pop())
                        if s in opp_free_slots[actor]:
                            opp_free_slots[actor].remove(s)
                    for tid in cons_tids:
                        place_for_opp(actor, tid)
                else:
                    for c_str in e.get('consumed', ()):
                        place_for_opp(actor, pool.take(c_str))
            if typ in ('daiminkan', 'ankan', 'kakan'):
                pending_kan = True

    # Track which physical tile IDs are required by scheduled future events so we
    # never disturb them if we need to construct a synthetic tenpai hand for an
    # opponent's riichi declaration.
    scheduled_tids = {t for t in wall if t is not None}

    # Fill all remaining wall slots with unused distinct physical tiles
    rem = iter(pool.remaining())
    for i in range(136):
        if wall[i] is None:
            wall[i] = next(rem)

    # 4. Reset clean RiichiEnv and step through all public moves up to now
    env = RiichiEnv(game_mode='4p-red-single', rule=tenhou_rule(), seed=0)
    obs = env.reset(wall=wall, scores=scores, honba=honba, kyotaku=kyotaku, round_wind=round_wind, oya=oya)

    kind_to_int = {
        'dahai': 0, 'chi': 1, 'pon': 2, 'daiminkan': 3,
        'reach': 5, 'ankan': 8, 'kakan': 9,
    }
    moves = []
    for e in events[1:]:
        typ = e['type']
        if typ in kind_to_int:
            moves.append((
                int(e['actor']),
                kind_to_int[typ],
                e.get('pai') if typ in ('dahai', 'chi', 'pon', 'daiminkan', 'kakan') else None,
                tuple(e.get('consumed', ())) if typ in ('chi', 'pon', 'daiminkan', 'ankan', 'kakan') else (),
            ))

    rng = np.random.default_rng(0)
    ones_34 = np.full((34,), 0.25, dtype=np.float64)
    cursor = 0
    while cursor < len(moves) and not env.done():
        actor, k_int, pai_str, cons = moves[cursor]
        choices = {}
        if actor in obs:
            act = _match_action_by_type_red(obs[actor].legal_actions(), k_int, pai_str, cons)
            if k_int == 5 and actor != pid and env.phase == Phase.WaitAct:
                # Opponent declared riichi: ALWAYS verify that removing the upcoming
                # riichi declaration discard leaves a 13-tile tenpai hand! Otherwise
                # riichi might be legal for a *different* discard, failing on cursor+1.
                decl_pai = moves[cursor + 1][2] if (cursor + 1 < len(moves) and moves[cursor + 1][0] == actor) else None
                decl_sig = parse_public_pai(decl_pai) if decl_pai is not None else None
                cur_hand = list(env.hands[actor])
                keep_decl = None
                if decl_sig is not None:
                    for i, t in enumerate(cur_hand):
                        if (t // 4, int(t in RED_TILES)) == decl_sig:
                            keep_decl = cur_hand.pop(i)
                            break
                if keep_decl is None:
                    keep_decl = cur_hand.pop()
                if act is None or not _is_legal_tenpai(cur_hand):
                    cur_wall = list(env.wall)
                    new_hands = [list(h) for h in env.hands]
                    swap_slots = []
                    swap_pool = []
                    # All non-scheduled tiles in wall (including unrevealed dead-wall tiles;
                    # revealed dora indicators & scheduled rinshan draws are in scheduled_tids!)
                    for idx in range(len(cur_wall)):
                        if cur_wall[idx] not in scheduled_tids:
                            swap_slots.append(('wall', idx))
                            swap_pool.append(cur_wall[idx])
                    for other in range(4):
                        if other != pid and other != actor:
                            for idx, t in enumerate(new_hands[other]):
                                if t not in scheduled_tids:
                                    swap_slots.append(('hand', other, idx))
                                    swap_pool.append(t)

                    # ONLY pin scheduled tiles that form complete 3-of-a-kind triplets
                    # (reserved for a future post-riichi ankan by `actor`).
                    sched_in_hand = [t for t in cur_hand if t in scheduled_tids]
                    sched_counts = Counter(t // 4 for t in sched_in_hand)
                    locked_tts = {tt for tt, cnt in sched_counts.items() if cnt == 3}
                    locked = [t for t in sched_in_hand if (t // 4) in locked_tts]
                    forbidden_tts = set(locked_tts)
                    for tt in locked_tts:
                        if tt < 27:
                            r_tt = tt % 9
                            for d in (-2, -1, 1, 2):
                                if 0 <= r_tt + d <= 8:
                                    forbidden_tts.add(tt + d)
                    free_hand = [t for t in cur_hand if t not in locked]
                    if locked and len(free_hand) % 3 == 1:
                        # Filter swap_pool to tiles not touching locked triplets when enough exist
                        clean_idx = [i for i, t in enumerate(swap_pool) if (t // 4) not in forbidden_tts]
                        if len(clean_idx) >= len(free_hand) + 12:
                            sub_slots = [swap_slots[i] for i in clean_idx]
                            sub_pool = [swap_pool[i] for i in clean_idx]
                            clean_free = list(free_hand)
                            for oi, ot in enumerate(clean_free):
                                if (ot // 4) in forbidden_tts:
                                    rep_i = next((pi for pi, pt in enumerate(sub_pool) if (pt // 4) not in forbidden_tts), None)
                                    if rep_i is not None:
                                        clean_free[oi], sub_pool[rep_i] = sub_pool[rep_i], clean_free[oi]
                            rep_free, new_sub = _ensure_tenpai_13(clean_free, sub_pool, rng)
                            for loc, tid in zip(sub_slots, new_sub):
                                if loc[0] == 'wall':
                                    cur_wall[loc[1]] = tid
                                else:
                                    new_hands[loc[1]][loc[2]] = tid
                            repaired = rep_free + locked
                        else:
                            rep_free, new_pool = _ensure_tenpai_13(free_hand, swap_pool, rng)
                            for loc, tid in zip(swap_slots, new_pool):
                                if loc[0] == 'wall':
                                    cur_wall[loc[1]] = tid
                                else:
                                    new_hands[loc[1]][loc[2]] = tid
                            repaired = rep_free + locked
                    else:
                        repaired, new_pool = _ensure_tenpai_13(cur_hand, swap_pool, rng)
                        for loc, tid in zip(swap_slots, new_pool):
                            if loc[0] == 'wall':
                                cur_wall[loc[1]] = tid
                            else:
                                new_hands[loc[1]][loc[2]] = tid
                    new_hands[actor] = repaired + [keep_decl]
                    env.hands = new_hands
                    env.wall = cur_wall
                    obs = {pl: ob for pl, ob in env.get_observations().items() if ob.legal_actions()}
                    act = _match_action_by_type_red(obs[actor].legal_actions(), k_int, pai_str, cons)
            elif k_int == 8 and actor != pid and act is None and env.phase == Phase.WaitAct and cons:
                # Post-riichi ankan requires the 4 kan tiles to be a pure isolated triplet+draw
                # whose removal does not alter the remaining 10-tile tenpai waits.
                ankan_tt = parse_public_pai(cons[0])[0]
                forbidden_tts = {ankan_tt}
                if ankan_tt < 27:
                    r_tt = ankan_tt % 9
                    for d in (-2, -1, 1, 2):
                        if 0 <= r_tt + d <= 8:
                            forbidden_tts.add(ankan_tt + d)
                cur_hand = list(env.hands[actor])
                kan_tiles = [t for t in cur_hand if t // 4 == ankan_tt]
                other_tiles = [t for t in cur_hand if t // 4 != ankan_tt]
                if len(kan_tiles) == 4 and len(other_tiles) >= 1:
                    cur_wall = list(env.wall)
                    new_hands = [list(h) for h in env.hands]
                    swap_slots = []
                    swap_pool = []
                    for idx in range(len(cur_wall)):
                        if cur_wall[idx] not in scheduled_tids and (cur_wall[idx] // 4) not in forbidden_tts:
                            swap_slots.append(('wall', idx))
                            swap_pool.append(cur_wall[idx])
                    for other in range(4):
                        if other != pid and other != actor:
                            for idx, t in enumerate(new_hands[other]):
                                if t not in scheduled_tids and (t // 4) not in forbidden_tts:
                                    swap_slots.append(('hand', other, idx))
                                    swap_pool.append(t)
                    # First evict any tiles in `other_tiles` that touch `forbidden_tts` so
                    # `ankan(ankan_tt)` is guaranteed mathematically wait-invariant!
                    clean_other = list(other_tiles)
                    clean_pool = list(swap_pool)
                    for oi, ot in enumerate(clean_other):
                        if (ot // 4) in forbidden_tts and clean_pool:
                            rep_i = next((pi for pi, pt in enumerate(clean_pool) if (pt // 4) not in forbidden_tts), None)
                            if rep_i is not None:
                                clean_other[oi], clean_pool[rep_i] = clean_pool[rep_i], clean_other[oi]
                    repaired, new_pool = _ensure_tenpai_13(clean_other, clean_pool, rng)
                    for loc, tid in zip(swap_slots, new_pool):
                        if loc[0] == 'wall':
                            cur_wall[loc[1]] = tid
                        else:
                            new_hands[loc[1]][loc[2]] = tid
                    new_hands[actor] = repaired + kan_tiles
                    env.hands = new_hands
                    env.wall = cur_wall
                    obs = {pl: ob for pl, ob in env.get_observations().items() if ob.legal_actions()}
                    act = _match_action_by_type_red(obs[actor].legal_actions(), k_int, pai_str, cons)
            if act is not None:
                choices[actor] = act
                cursor += 1
        # Fill PASS (type 7) for any other active responders in this window
        for p, ob in obs.items():
            if p not in choices:
                pass_act = _match_action_by_type_red(ob.legal_actions(), 7)
                if pass_act is None:
                    raise RuntimeError(f'No PASS action for seat {p} while replaying cursor {cursor}/{len(moves)}')
                choices[p] = pass_act
        obs = env.step(choices)

    if cursor != len(moves):
        raise RuntimeError(f'Public physical replay stalled at {cursor}/{len(moves)}')

    # If the latest public event is a draw (tsumo) or reach_accepted, any
    # lingering WaitResponse window on a synthetic opponent hand must PASS so
    # base_env advances to the exact current WaitAct decision phase!
    if events[-1]['type'] in ('tsumo', 'reach_accepted'):
        guard = 0
        while not env.done() and guard < 4:
            if pid in obs and obs[pid].legal_actions() and env.phase == Phase.WaitAct:
                break
            if env.phase == Phase.WaitResponse:
                pass_choices = {}
                for p, ob in obs.items():
                    pa = _match_action_by_type_red(ob.legal_actions(), 7)
                    if pa is None:
                        break
                    pass_choices[p] = pa
                if len(pass_choices) == len(obs) and pass_choices:
                    obs = env.step(pass_choices)
                    guard += 1
                    continue
            break

    validate_state(env, sum(scores) + kyotaku * 1000)
    return env
