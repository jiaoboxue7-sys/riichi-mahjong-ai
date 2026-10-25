"""Transparent baseline policies; neural checkpoints currently decide DISCARD only."""
import random

from env_adapter import RED_TILES
from riichienv import calculate_shanten


class BaselineAgent:
    def __init__(self, policy='shanten', seed=0):
        if policy not in ('shanten', 'random', 'tsumogiri'):
            raise ValueError(policy)
        self.policy = policy
        self.rng = random.Random(seed)

    def choose(self, view):
        actions = view.candidates
        # All benchmark agents accept legal wins. This is an explicit helper,
        # not a trained global strategy (e.g. intentional win refusal).
        wins = [i for i, a in enumerate(actions) if a.kind in ('ron', 'tsumo')]
        if wins:
            return wins[0]
        if self.policy == 'random':
            return self.rng.randrange(len(actions))
        riichi = [i for i, a in enumerate(actions) if a.kind == 'riichi']
        if riichi and self.policy != 'tsumogiri':
            return riichi[0]
        discards = [i for i, a in enumerate(actions) if a.kind == 'discard']
        if discards:
            return self.choose_discard(view, discards)
        passes = [i for i, a in enumerate(actions) if a.kind == 'pass']
        if passes:
            return passes[0]
        raise RuntimeError(f'No supported action: {actions}')

    def choose_discard(self, view, indices):
        if self.policy == 'tsumogiri':
            return next((i for i in indices if view.candidates[i].tile == view.drawn_tile), indices[0])
        def score(index):
            tile = view.candidates[index].tile
            after = list(view.hand)
            after.remove(tile)
            return calculate_shanten(after), tile in RED_TILES, tile
        return min(indices, key=score)


class NeuralDiscardAgent(BaselineAgent):
    """Same win/riichi/pass helpers for MLP and Transformer; legal discards only."""
    def __init__(self, architecture, checkpoint):
        super().__init__('shanten')
        import torch
        from transformer import MahjongTransformer
        from train_transformer import MahjongMLP
        if architecture not in ('mlp', 'transformer'):
            raise ValueError(architecture)
        self.torch = torch
        self.model = MahjongTransformer() if architecture == 'transformer' else MahjongMLP()
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if 'state_dict' in saved:
            if saved.get('architecture') != architecture:
                raise ValueError('Checkpoint architecture mismatch')
            saved = saved['state_dict']
        self.model.load_state_dict(saved)
        self.model.eval()

    def choose_discard(self, view, indices):
        with self.torch.inference_mode():
            logits = self.model(self.torch.tensor(view.counts, dtype=self.torch.float32))
        if not self.torch.isfinite(logits).all():
            raise RuntimeError('Model produced non-finite logits')
        # Do not argmax over all held types: riichi/kuikae can forbid held tiles.
        # Same type tie: keep the red five; stable physical-ID tie-break otherwise.
        return min(indices, key=lambda i: (-float(logits[view.candidates[i].tile // 4]),
                                          view.candidates[i].tile in RED_TILES,
                                          view.candidates[i].tile))
