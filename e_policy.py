"""E: action-conditioned outcome heads and public-state policy mixing."""
import copy
import math
import torch
from e_gate_features import gate_features, gate_size, phase_prior
from torch import nn
from v6_policy import forward_policy
from v6_public_context import encode_public
from v6_public_policy import collate_public

OBJECTIVES = ('win_round', 'avoid_deal_in', 'rank_utility')


def heads(width):
    return nn.Sequential(nn.LayerNorm(4*width), nn.Linear(4*width, 128), nn.SiLU(), nn.Linear(128, 3))


def features(base, batch):
    """Capture exactly the inputs to the V6 actor. Hook lasts for one serial forward."""
    captured = []
    handle = base.actor.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
    try:
        _, logits, _ = forward_policy(base, batch)
    finally:
        handle.remove()
    return logits, captured[0]


FLOOR = .02
CLIP = 3.
BETA = .25
ARMS = ('E2', 'E3', 'E4', 'E5', 'global')
LEARNED = ('E3', 'E5', 'global')


def centered(scores, mask):
    if (mask.dtype != torch.bool or scores.shape != (*mask.shape, 3)
            or not mask.any(1).all() or not torch.isfinite(scores[mask]).all()):
        raise ValueError('Invalid candidate scores or mask')
    valid = mask.unsqueeze(-1)
    avg = scores.masked_fill(~valid, 0).sum(1, keepdim=True)/valid.sum(1, keepdim=True)
    return (scores-avg).masked_fill(~valid, 0)


def variances(scores, mask):
    return centered(scores, mask).square().sum(1)/mask.sum(1, keepdim=True)


def scale_from_rows(rows):
    if rows.ndim != 2 or rows.size(1) != 3 or not len(rows) or not torch.isfinite(rows).all() or (rows < 0).any():
        raise ValueError('Invalid calibration rows')
    return rows.mean(0).sqrt().clamp_min(FLOOR)


def fuse(logits, scores, mask, weights, scale, beta=BETA):
    if not math.isfinite(beta) or beta < 0 or scale.shape != (3,) or not torch.isfinite(scale).all() or (scale < FLOOR).any():
        raise ValueError('Invalid score scale or fusion strength')
    if (weights.shape != (len(logits), 3) or (weights < 0).any()
            or not torch.allclose(weights.sum(-1), weights.new_ones(len(weights)))):
        raise ValueError('Invalid gate weights')
    z = (centered(scores, mask)/scale).clamp(-CLIP, CLIP)
    mixed = logits + beta*(z*weights[:, None]).sum(-1)
    if not torch.isfinite(mixed[mask]).all():
        raise ValueError('Nonfinite E action scores')
    return mixed.masked_fill(~mask, -torch.inf)


class EPolicy(nn.Module):
    def __init__(self, base, predictors, arm, scale=(1.,1.,1.), beta=BETA, temperature=1.):
        super().__init__()
        if arm not in ARMS or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Invalid E policy or temperature')
        self.arm, self.beta, self.temperature = arm, beta, temperature
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32))
        self.base = base.eval().requires_grad_(False)
        self.base.actor.requires_grad_(True)
        self.predictors = predictors.eval().requires_grad_(False)
        self.gate = nn.Sequential(nn.Linear(gate_size(base.width), 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.normal_(self.gate[-1].weight, std=.02)
        nn.init.zeros_(self.gate[-1].bias)
        # Subtract a frozen copy to start exactly at the prior while preserving
        # first-layer gradients, even on the first backward pass.
        self.anchor = copy.deepcopy(self.gate).requires_grad_(False)
        self.gate.requires_grad_(arm in LEARNED)
        self.eval()

    def prior(self, state):
        if self.arm in ('E4','E5'):
            return phase_prior(state)
        return state.new_full((len(state), 3), 1/3)

    def mix(self, state, context=None, equal=False, prior_only=False):
        if equal:
            return state.new_full((len(state), 3), 1/3)
        prior = self.prior(state)
        if prior_only or self.arm not in LEARNED:
            return prior
        if self.arm == 'global':
            context = state.new_zeros((len(state), self.gate[0].in_features))
        if context is None:
            raise ValueError('Dynamic gate requires public context')
        delta = self.gate(context) - self.anchor(context)
        return (prior.log() + delta/self.temperature).softmax(-1)

    def components(self, tiles, state, actions, mask, equal=False, prior_only=False):
        logits, x = features(self.base, (tiles, state, actions, mask))
        scores = self.predictors(x).sigmoid()
        ctx = None
        if self.arm in ('E3','E5') and not (equal or prior_only):
            ctx = gate_features(state, tiles, x, scores, mask)
        weights = self.mix(state, ctx, equal, prior_only)
        return fuse(logits, scores, mask, weights, self.scale, self.beta), weights, scores, logits

    def forward(self, tiles, state, actions, mask):
        mixed, weights, _, _ = self.components(tiles, state, actions, mask)
        return mixed, weights


class EAgent:
    """CPU inference. Only a restricted decision view is needed."""
    def __init__(self, model, equal=False, prior_only=False):
        self.model = model.eval()
        self.equal, self.prior_only = equal, prior_only

    @torch.inference_mode()
    def decide(self, view):
        x = encode_public(view)
        batch = collate_public([x])
        logits, w, scores, base = self.model.components(*batch, equal=self.equal, prior_only=self.prior_only)
        best = int(logits[0].argmax())
        def choice(weights):
            result = fuse(base, scores, batch[3], weights, self.model.scale, self.model.beta)
            return int(result[0].argmax())
        prior = self.model.prior(batch[1])
        return x.indices[best], dict(weights=w[0].tolist(), prior=prior[0].tolist(),
            chosen_scores=scores[0,best].tolist(), changed_vs_equal=best != choice(torch.full_like(w, 1/3)),
            changed_vs_prior=best != choice(prior), alternatives=len(x.indices))

    def choose(self, view):
        return self.decide(view)[0]
