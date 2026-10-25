"""Matched frozen-base ablations. No privileged data or calibration at inference."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from defensive_policy import DefensiveAgent, DefensivePolicy, encode_defensive
from full_policy import FullGamePolicy, encode
from event_policy import EventPolicy, LENGTH, inputs, sequence

FORMAT = 'frozen-event-ablation-v1'
SPECS = {
    'H0': dict(encoder='none', risk=False, payment=False, rank=False, rank_input=False),
    'H': dict(encoder='gru', risk=False, payment=False, rank=False, rank_input=False),
    'A': dict(encoder='gru', risk=True, payment=False, rank=False, rank_input=False),
    'B': dict(encoder='gru', risk=True, payment=True, rank=False, rank_input=False),
    'C': dict(encoder='gru', risk=True, payment=True, rank=True, rank_input=True),
    'D': dict(encoder='flat', risk=True, payment=True, rank=True, rank_input=True),
    'P': dict(encoder='pool', risk=True, payment=True, rank=True, rank_input=True),
    'R': dict(encoder='gru', risk=True, payment=True, rank=True, rank_input=False),
}


def tensor_hash(items):
    h = hashlib.sha256()
    for name, value in sorted(items.items()):
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class AblationPolicy(EventPolicy):
    def __init__(self, variant, base=None):
        if variant not in SPECS:
            raise ValueError('Unknown ablation variant')
        super().__init__(base)
        self.variant = variant
        self.spec = SPECS[variant].copy()
        if self.spec['encoder'] == 'flat':
            # A low-rank flatten projection avoids a 3072 -> 24 capacity jump.
            self.history = nn.Sequential(nn.Linear(32, 2), nn.GELU(), nn.Flatten(1),
                                         nn.Linear(LENGTH * 2, 24))
        elif self.spec['encoder'] == 'pool':
            self.history = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 24))
        elif self.spec['encoder'] == 'none':
            self.history = nn.Identity()
        self.base.requires_grad_(False)
        for enabled, module in ((self.spec['risk'], self.danger),
                                (self.spec['payment'], self.loss),
                                (self.spec['rank'], self.rank)):
            module.requires_grad_(enabled)
        if self.spec['encoder'] == 'none':
            for module in (self.event_kind, self.event_actor, self.event_tile, self.event_input):
                module.requires_grad_(False)
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def encode_history(self, tiles, tokens):
        if self.spec['encoder'] == 'none':
            return tiles.new_zeros((len(tiles), 24))
        tokens = tokens.long()
        valid = tokens[:, :, 0] != 0
        embedded = torch.cat((self.event_kind(tokens[:, :, 0]), self.event_actor(tokens[:, :, 1]),
            self.event_tile(tokens[:, :, 2]), tokens[:, :, 3:5].to(tiles.dtype),
            self.event_actor(tokens[:, :, 5]), self.event_tile(tokens[:, :, 6:10]).mean(2)), -1)
        x = F.gelu(self.event_input(embedded)) * valid[:, :, None]
        if self.spec['encoder'] == 'gru':
            output, _ = self.history(x)
            lengths = valid.sum(1).clamp_min(1)
            return output[torch.arange(len(tokens), device=tokens.device), lengths - 1]
        if self.spec['encoder'] == 'flat':
            # Mask after the biased per-event projection as well.
            projected = self.history[1](self.history[0](x)) * valid[:, :, None]
            return self.history[3](projected.flatten(1))
        pooled = x.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        return self.history(pooled)

    def predict(self, tiles, global_state, actions, mask, tokens, context, base_logits=None):
        h = self.encode_history(tiles, tokens)
        state = self.state(torch.cat((global_state, h, context, self.board(tiles.flatten(1))), -1))
        expanded = state[:, None].expand(-1, actions.shape[1], -1)
        target = torch.cat((expanded, actions[:, :, 12:47], actions[:, :, 81:82], actions[:, :, 119:]), -1)
        risk = self.danger(target) if self.spec['risk'] else None
        payment = F.softplus(self.loss(target)) if self.spec['payment'] else None
        rank = self.rank(state) if self.spec['rank'] else None
        z3 = actions.new_zeros((*actions.shape[:2], 3))
        risk_feature = risk.sigmoid() * actions[:, :, 0:1] if risk is not None else z3
        expected = risk_feature * payment if payment is not None else z3
        rank_feature = (rank.softmax(-1)[:, None].expand(-1, actions.shape[1], -1)
                        if self.spec['rank_input'] else actions.new_zeros((*actions.shape[:2], 4)))
        features = torch.cat((actions, expanded, rank_feature, risk_feature, expected), -1)
        if base_logits is None:
            with torch.no_grad():
                base_logits = self.base(tiles, global_state, actions, mask)[0]
        logits = (base_logits.detach() + self.actor(features).squeeze(-1)).masked_fill(~mask, -torch.inf)
        return dict(logits=logits, risk_logits=risk, loss_scaled=payment, rank_logits=rank)


def matched_models(seed, variants=tuple(SPECS), baseline='defensive_results/best.pth'):
    """Copy every common tensor explicitly, independent of constructor RNG use."""
    torch.manual_seed(seed)
    reference = EventPolicy(DefensiveAgent(checkpoint=baseline).model)
    shared = reference.state_dict()
    models = {}
    for variant in variants:
        torch.manual_seed(seed + 1000)  # deterministic private encoder initialization
        model = AblationPolicy(variant, deepcopy(reference.base))
        values = model.state_dict()
        for name in values:
            if name in shared and values[name].shape == shared[name].shape:
                values[name] = shared[name].clone()
        model.load_state_dict(values)
        models[variant] = model
    return models


def save(model, path, **metadata):
    torch.save(dict(format=FORMAT, variant=model.variant, spec=model.spec,
        width=model.base.core.width, use_local_patterns=model.base.core.use_local_patterns,
        state_dict=model.state_dict(), **metadata), path)


class AblationAgent:
    def __init__(self, checkpoint=None, model=None):
        if checkpoint is not None:
            saved = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
            if saved['format'] != FORMAT or saved['spec'] != SPECS[saved['variant']]:
                raise ValueError('Unsupported ablation checkpoint')
            base = DefensivePolicy(FullGamePolicy(saved['width'], saved['use_local_patterns']))
            model = AblationPolicy(saved['variant'], base)
            model.load_state_dict(saved['state_dict'])
        if model is None:
            raise ValueError('Provide model or checkpoint')
        self.model = model.eval()

    def choose(self, view):
        basic = encode(view)
        if len(basic.indices) == 1:
            return basic.indices[0]
        x = encode_defensive(view); tokens, context = sequence(view)
        with torch.inference_mode():
            out = self.model.predict(*inputs([(x, tokens, context)]))
        return x.indices[int(out['logits'][0].argmax())]
