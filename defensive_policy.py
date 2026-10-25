"""Learned full policy with observable defensive and candidate afterstate features.

No action is overridden by rules. Derived features use no opponent hand or wall.
The two ranking auxiliaries are explicit priors, not human action labels or EV.
"""
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from env_adapter import RED_TILES
from full_policy import FullGamePolicy, Encoded, encode, collate
from riichienv import HandEvaluator, Conditions, Meld, MeldType, calculate_shanten

FORMAT = 'defensive-afterstate-v1'
# First 34 entries: actual own counts after candidate discard, normalized /4.
# Others below are deliberately named for reproducibility and auxiliary targets.
NAMES = ('discard', 'shanten', 'ukeire', 'shape_waits', 'ron_ukeire',
         'min_ron_points', 'furiten', 'red', 'dora', 'melds', 'riichi_opponents',
         'safe_all_riichi', 'safe_1', 'safe_2', 'safe_3',
         'suji_1', 'suji_2', 'suji_3', 'visible_target', 'own_riichi',
         'turn', 'best_shanten', 'closed', 'value_yakuhai')
EXTRA = 34 + len(NAMES)
INDEX = {name: 85+34+i for i, name in enumerate(NAMES)}


def native_melds(view):
    result = []
    for i, tiles in enumerate(view.melds[view.player_id]):
        if len(tiles) == 4 and not view.meld_opened:
            raise ValueError('Public open/closed kan metadata required for afterstate scoring')
        opened = view.meld_opened[view.player_id][i] if view.meld_opened else True
        kind = (MeldType.Daiminkan if opened else MeldType.Ankan) if len(tiles)==4 else (
            MeldType.Pon if len({t//4 for t in tiles})==1 else MeldType.Chi)
        result.append(Meld(kind, list(tiles), opened))
    return result


def dora_type(q):
    if q < 27:
        return q//9*9 + (q%9+1)%9
    return 27+(q-27+1)%4 if q<31 else 31+(q-31+1)%3


def encode_defensive(view):
    base = encode(view)
    pid = view.player_id
    opponents = [(pid+i)%4 for i in (1,2,3)]
    threats = [p for p in opponents if view.riichi_declared[p]]
    visible_ids = set(view.hand) | set(view.dora_indicators)
    visible_ids.update(t for r in view.discards for t in r)
    visible_ids.update(t for ms in view.melds for m in ms for t in m)
    visible = Counter(t//4 for t in visible_ids)
    rivers = [{t//4 for t in r} for r in view.discards]
    dora = Counter(dora_type(t//4) for t in view.dora_indicators)
    ownmelds = native_melds(view)
    closed = not any(m.opened for m in ownmelds)
    minshanten = min((calculate_shanten([t for t in view.hand if t != c.tile])
                     for c in view.candidates if c.kind=='discard'), default=6)
    features = []
    cache = {}
    for index in base.indices:
        action = view.candidates[index]
        f = np.zeros(EXTRA, dtype=np.float32)
        values = {name: 0. for name in NAMES}
        values.update(riichi_opponents=len(threats)/3, own_riichi=view.riichi_declared[pid],
                      turn=len(view.discards[pid])/24, best_shanten=minshanten/6,
                      closed=closed, melds=len(ownmelds)/4,
                      value_yakuhai=sum(len(m.tiles)>=3 and len({t//4 for t in m.tiles})==1
                          and m.tiles[0]//4 in (31,32,33,27+view.round_wind,27+(pid-view.oya)%4)
                          for m in ownmelds)/4)
        after = list(view.hand)
        if action.kind=='discard':
            after.remove(action.tile)
            values['discard'] = 1
            q = action.tile//4
            for rel,p in enumerate(opponents,1):
                values[f'safe_{rel}'] = q in rivers[p]
                # Suji is only a weak feature, NEVER marked guaranteed safe.
                values[f'suji_{rel}'] = q<27 and any(0<=q%9+d<9 and q+d in rivers[p] for d in (-3,3))
            values['safe_all_riichi'] = bool(threats) and all(q in rivers[p] for p in threats)
            values['visible_target'] = visible[q]/4
            # Drawn vs hand-discard copies have identical afterstate summaries.
            key = tuple(sorted(after))
            if key not in cache:
                s = calculate_shanten(after)
                improvements, waits = [], []
                for k in range(34):
                    unseen = 4-visible[k]
                    available = [k*4+i for i in range(4) if k*4+i not in after]
                    if unseen>0 and available and calculate_shanten(after+[available[0]])<s:
                        improvements.append((k,unseen))
                legal_waits, points = [], []
                furiten = False
                if s==0:
                    calc = HandEvaluator(after, ownmelds)
                    waits = calc.get_waits()
                    # Own current discard becomes public BEFORE subsequent ron.
                    furiten = bool(set(waits) & (rivers[pid] | {q}))
                    conditions = Conditions(riichi=view.riichi_declared[pid],
                        player_wind=(pid-view.oya)%4, round_wind=view.round_wind)
                    for w in waits:
                        available = [w*4+i for i in range(4) if w*4+i not in visible_ids]
                        valid = []
                        for winning in available:
                            result = calc.calc(winning,list(view.dora_indicators),conditions)
                            if result.is_win:
                                valid.append(result.ron_agari)
                        if valid and not furiten:
                            legal_waits.append((w,len(valid)))
                            points.extend(valid)
                cache[key] = dict(shanten=s/6, ukeire=sum(n for _,n in improvements)/136,
                    shape_waits=len(waits)/34, ron_ukeire=sum(n for _,n in legal_waits)/136,
                    min_ron_points=min(points,default=0)/48000, furiten=furiten)
            values.update(cache[key])
        counts = Counter(t//4 for t in after)
        f[:34] = [counts[q]/4 for q in range(34)]
        values['red'] = sum(t in RED_TILES for t in after)/3
        values['dora'] = sum(counts[q]*n for q,n in dora.items())/4
        f[34:] = [values[n] for n in NAMES]
        features.append(f)
    return Encoded(base.tiles, base.global_state,
                   np.concatenate((base.actions,np.stack(features)),axis=1),base.indices)


class DefensivePolicy(nn.Module):
    def __init__(self, core=None):
        super().__init__()
        self.core = core if core is not None else FullGamePolicy(use_local_patterns=True)
        self.assessment = nn.Sequential(nn.Linear(EXTRA+32,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        # Exactly preserve the starting actor; all extra effects are learned.
        nn.init.zeros_(self.assessment[-1].weight)
        nn.init.zeros_(self.assessment[-1].bias)

    def forward(self, tiles, global_state, actions, mask):
        logits,value = self.core(tiles,global_state,actions[:,:,:85],mask)
        g = global_state[:,None].expand(-1,actions.shape[1],-1)
        residual = self.assessment(torch.cat((actions[:,:,85:],g),-1)).squeeze(-1)
        return (logits+residual).masked_fill(~mask,-torch.inf),value


class DefensiveAgent:
    def __init__(self, model=None, checkpoint=None):
        if checkpoint is not None:
            saved = torch.load(Path(checkpoint),map_location='cpu',weights_only=True)
            if saved['format'] != FORMAT:
                raise ValueError('Unsupported defensive checkpoint')
            core = FullGamePolicy(saved['width'],saved['use_local_patterns'])
            model = DefensivePolicy(core)
            model.load_state_dict(saved['state_dict'])
        if model is None:
            raise ValueError('Provide model or checkpoint')
        self.model = model.eval()

    def choose(self,view):
        # Avoid unnecessary shape enumeration for completely forced turns.
        base = encode(view)
        if len(base.indices)==1:
            return base.indices[0]
        x = encode_defensive(view)
        with torch.inference_mode():
            logits,_ = self.model(*collate([x]))
        return x.indices[int(logits[0].argmax())]


def save_defensive(model,path,**metadata):
    torch.save(dict(format=FORMAT,width=model.core.width,
                    use_local_patterns=model.core.use_local_patterns,
                    feature_names=NAMES,state_dict=model.state_dict(),**metadata),path)


def ranking_pairs(actions,mask):
    """General train-only priors, no seed/tile-name special cases.

    Fold: 2+ best shanten versus riichi when an all-threat genbutsu exists.
    Shape: no riichi threat; wider legal ron wait at no lower minimum points,
    or wider 1-shanten progress with equal red/dora and public-yaku potential.
    """
    col = lambda name: actions[:,:,INDEX[name]]
    disc = (col('discard')>.5)&mask
    safe = col('safe_all_riichi')>.5
    weak = (col('best_shanten')>=1.99/6)&(col('riichi_opponents')>0)&(col('own_riichi')<.5)
    good = disc&safe&weak
    bad = disc&~safe&weak
    defense = good[:,:,None]&bad[:,None,:]
    no_threat = col('riichi_opponents')==0
    s = col('shanten')
    ron = col('ron_ukeire')
    points = col('min_ron_points')
    ready = (s.abs()<1e-5)&(ron>0)
    shape = (disc&no_threat&ready)[:,:,None] & (disc&ready)[:,None,:]
    shape &= (ron[:,:,None]>ron[:,None,:]+.5/136)&(points[:,:,None]>=points[:,None,:]-1e-5)
    # One-away comparisons retain red/dora and already secured public yaku.
    one = disc&no_threat&((s-1/6).abs()<1e-3)&(col('value_yakuhai')>0)
    onepair = one[:,:,None]&one[:,None,:]
    onepair &= (col('ukeire')[:,:,None]>col('ukeire')[:,None,:]+1.5/136)
    for n in ('red','dora','value_yakuhai'):
        z=col(n)
        onepair &= (z[:,:,None]-z[:,None,:]).abs()<1e-5
    return defense,shape|onepair


def ranking_loss(logits,pairs,margin=.5):
    differences=logits[:,:,None]-logits[:,None,:]
    # Index first: padded -inf - -inf must never enter loss/gradient.
    return F.softplus(margin-differences[pairs]).mean() if pairs.any() else logits[torch.isfinite(logits)].sum()*0
