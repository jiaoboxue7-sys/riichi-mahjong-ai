"""E1-B policy adapter. Disable safety score for mixed action types."""
import torch
from torch import nn
from e_policy import EPolicy, heads, fuse
from e_gate_features import gate_features
from train_e1b import risk_head, combined_logits


class MixedPredictors(nn.Module):
    def __init__(self, width, e1, e1b, offset):
        super().__init__()
        self.original = heads(width)
        self.original.load_state_dict(e1)
        self.risk = risk_head(width)
        self.risk.load_state_dict(e1b)
        self.offset = float(offset)

    def forward(self, x, actions, mask):
        discard = actions[...,0].bool() & mask
        logits = combined_logits(self.original,self.risk,self.offset,x,discard)
        scores = logits.sigmoid()
        mixed = discard.any(1) & ((~discard)&mask).any(1)
        scores = scores.clone()
        scores[:,:,1] = torch.where(mixed[:,None], torch.zeros_like(scores[:,:,1]), scores[:,:,1])
        return scores


class E1BPolicy(EPolicy):
    def components(self, tiles, state, actions, mask, equal=False, prior_only=False):
        from e_policy import features
        logits, x = features(self.base,(tiles,state,actions,mask))
        scores = self.predictors(x,actions,mask)
        ctx = None
        if self.arm in ('E3','E5') and not (equal or prior_only):
            ctx = gate_features(state,tiles,x,scores,mask)
        weights = self.mix(state,ctx,equal,prior_only)
        return fuse(logits,scores,mask,weights,self.scale,self.beta),weights,scores,logits
