"""Exact 6x suit-permutation symmetry augmentation for v7 batches.

Permuting the three suited sets (Man / Pin / Sou, 3! = 6 permutations) leaves
all Riichi Mahjong rules, optimal actions, waits, tenpai states, deal-in scores,
and final ranks 100% invariant while multiplying effective training data by 6x.
"""
import itertools
import torch

SUIT_PERMS = tuple(itertools.permutations((0, 1, 2)))


def _build_tile_maps():
    maps_34 = []
    maps_35 = []
    for p in SUIT_PERMS:
        # New index dst receives old index src -> gather index inv_map[dst] = src
        m34 = []
        for dst_suit in range(3):
            src_suit = p[dst_suit]
            for r in range(9):
                m34.append(src_suit * 9 + r)
        m34.extend(range(27, 34))
        # Forward map for token IDs: fwd[old_tt] = new_tt
        fwd35 = [0] * 35
        for new_tt, old_tt in enumerate(m34):
            fwd35[old_tt] = new_tt
        fwd35[34] = 34
        maps_34.append(torch.tensor(m34, dtype=torch.long))
        maps_35.append(torch.tensor(fwd35, dtype=torch.long))
    return maps_34, maps_35


_GATHER_34, _FWD_35 = _build_tile_maps()


def augment_v7_batch(batch, perm_idx=None):
    """Apply a suit permutation (0..5) to a collated v7 training batch in-place/copy.

    If perm_idx is None, samples uniformly from 0..5 (0 = identity).
    """
    if perm_idx is None:
        perm_idx = int(torch.randint(0, 6, (1,)).item())
    if perm_idx == 0:
        return batch

    dev = batch['tiles'].device
    g34 = _GATHER_34[perm_idx].to(dev)
    f35 = _FWD_35[perm_idx].to(dev)

    out = dict(batch)
    # 1. tiles: (B, 34, C)
    out['tiles'] = batch['tiles'][:, g34, :]

    # 2. events: (B, L, 7), col 2 is tile_type in 0..34
    ev = batch['events'].clone()
    ev[:, :, 2] = f35[ev[:, :, 2]]
    out['events'] = ev

    # 3. actions: (B, A, 86), slices 12:46 (target) and 47:81 (consumed)
    act = batch['actions'].clone()
    act[:, :, 12:46] = act[:, :, 12:46][:, :, g34]
    act[:, :, 47:81] = act[:, :, 47:81][:, :, g34]
    out['actions'] = act

    # 4. Belief tile-indexed targets: (B, 3, 34)
    out['opp_ron_waits'] = batch['opp_ron_waits'][:, :, g34]
    out['opp_hand_counts'] = batch['opp_hand_counts'][:, :, g34]
    return out
