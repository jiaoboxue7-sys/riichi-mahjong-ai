"""Public-only inputs for E policies, shared by replay and deployment."""
from functools import lru_cache
import torch
from torch.nn import functional as F
from env_adapter import ENGINE_VERSION  # resolves project-local riichienv
from riichienv import calculate_shanten
from defensive_policy import dora_type

PRIOR = ((.45,.30,.25), (.45,.30,.25), (.40,.30,.30), (.40,.30,.30),
         (.35,.30,.35), (.35,.30,.35), (.30,.30,.40), (.25,.25,.50))


def phase_prior(state):
    wind, hand = state[:,12:16], state[:,32:36]
    for x in (wind, hand):
        if not (((x == 0) | (x == 1)).all() and (x.sum(1) == 1).all()):
            raise ValueError('Invalid round wind or hand number')
    idx = 4*wind.argmax(1) + hand.argmax(1)
    return state.new_tensor(PRIOR)[idx.clamp_max(7)]


@lru_cache(maxsize=65536)
def efficiency(counts, seen):
    # Physical copies are interchangeable for shanten only. A discarded tile
    # stays visible. Ukeire counts unseen copies, not guaranteed live draws.
    hand = [4*k+j for k,n in enumerate(counts) for j in range(n)]
    if not hand or len(hand) % 3 == 0:
        return 0., 0., 0.
    options = [hand] if len(hand)%3 == 1 else [
        hand[:i]+hand[i+1:] for i,t in enumerate(hand) if t%4 == 0]
    values = [calculate_shanten(h) for h in options]
    best = min(values)
    improving = 0
    for h, value in zip(options, values):
        if value != best:
            continue
        total = 0
        for k,n in enumerate(seen):
            if n == 4:
                continue
            tile = next(t for t in range(4*k,4*k+4) if t not in h)
            if calculate_shanten(h+[tile]) < best:
                total += 4-n
        improving = max(improving, total)
    return best/8, float(best == 0), improving/136


def hand_features(tiles, state):
    counts = (4*tiles[:,:,0]).round()
    seen = (4*tiles[:,:,20]).round()
    if ((counts < 0) | (counts > 4) | (seen < counts) | (seen > 4)).any():
        raise ValueError('Inconsistent hand or visible tile counts')
    rows = torch.cat([counts, seen], 1).to(torch.int32).cpu().tolist()
    shape = state.new_tensor([efficiency(tuple(r[:34]), tuple(r[34:])) for r in rows])
    dora = (tiles[:,:,3]*4 * (counts+4*tiles[:,:,8])[:,[dora_type(k) for k in range(34)]]).sum(1)
    reds = tiles[:,:,1].sum(1)
    # Fraction of concealed tiles seen in every riichi opponent's own river.
    threats = state[:,5:8].bool()
    safe = ((tiles[:,:,5:8] > 0) | ~threats[:,None]).all(-1) & threats.any(1)[:,None]
    fraction = (safe*counts).sum(1)/counts.sum(1).clamp_min(1)
    return torch.cat((shape, torch.stack((dora/8, reds/3, fraction), 1)), 1)


def gate_size(width):
    return 46 + width + 6 + 9


def gate_features(state, tiles, action_features, scores, mask):
    if not mask.any(1).all():
        raise ValueError('Missing legal actions')
    # All valid actions share the same pooled Transformer context.
    width = action_features.size(-1)//4
    first = mask.long().argmax(1)
    context = action_features[torch.arange(len(state), device=state.device), first, :width]
    context = F.layer_norm(context, (width,))
    valid = mask.unsqueeze(-1)
    mean = scores.masked_fill(~valid, 0).sum(1)/valid.sum(1)
    high = scores.masked_fill(~valid, -torch.inf).amax(1)
    low = scores.masked_fill(~valid, torch.inf).amin(1)
    out = torch.cat((state, context, hand_features(tiles, state), mean, high, high-low), 1)
    if not torch.isfinite(out).all():
        raise ValueError('Invalid gate inputs')
    return out
