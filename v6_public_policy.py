"""Versioned 21/46 public-context policy, preserving the 256/8/8 v6 trunk."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from v6_policy import (V6Policy, PUBLIC_FORMAT, FEATURE_V2, REGULARIZATION_SCHEMA,
                       dropout_probability, forward_policy)
from v6_public_context import SCHEMA, TILE_CHANNELS, GLOBAL_SIZE, encode_public


class PublicContextPolicy(V6Policy):
    tile_channels, global_size = TILE_CHANNELS, GLOBAL_SIZE
    checkpoint_format = PUBLIC_FORMAT

    def __init__(self, width=256, num_layers=8, num_heads=8, *, block_dropout=.1, riichi_head_dropout=.1):
        super().__init__(width, num_layers, num_heads, block_dropout=block_dropout,
                         riichi_head_dropout=riichi_head_dropout)
        for name, size in [('tile_features', TILE_CHANNELS), ('global_features', GLOBAL_SIZE)]:
            old = getattr(self, name)
            new = nn.Linear(size, width)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :old.in_features].copy_(old.weight)
                new.bias.copy_(old.bias)
            setattr(self, name, new)

    def forward(self, tiles, global_state, actions, mask):
        if tiles.shape != (len(actions), 34, TILE_CHANNELS) or global_state.shape != (len(actions), GLOBAL_SIZE):
            raise ValueError('Public context requires exactly 21 tile channels and 46 global features')
        extra = global_state[:, 32:]
        if (not torch.isfinite(extra).all() or not ((extra >= 0) & (extra <= 1)).all()
                or not (((extra[:, :4] == 0) | (extra[:, :4] == 1)).all())
                or not (extra[:, :4].sum(-1) == 1).all()
                or not (((extra[:, 5] == 0) | (extra[:, 5] == 1)).all())
                or not torch.equal(extra[:, 5].bool(), extra[:, 6] == 0)):
            raise ValueError('Invalid public global features')
        known = tiles[:, :, 20]
        if not torch.isfinite(known).all() or not ((known >= 0) & (known <= 1)).all():
            raise ValueError('Invalid visible tile counts')
        return super().forward(tiles, global_state, actions, mask)


def save_public_checkpoint(model, path, **metadata):
    if not isinstance(model, PublicContextPolicy):
        raise ValueError('Public checkpoint requires PublicContextPolicy')
    reserved = {'format','width','num_layers','num_heads','action_size','aux','feature_schema',
                'use_local_patterns','state_dict','regularization','public_context'}
    if reserved.intersection(metadata):
        raise ValueError('Metadata cannot replace checkpoint schema')
    torch.save(dict(format=PUBLIC_FORMAT,width=model.width,num_layers=model.num_layers,
        num_heads=model.num_heads,action_size=86,aux=True,feature_schema=FEATURE_V2,use_local_patterns=True,
        public_context=dict(schema=SCHEMA,tile_channels=TILE_CHANNELS,global_size=GLOBAL_SIZE),
        regularization=dict(schema=REGULARIZATION_SCHEMA,block_dropout=model.block_dropout,
                            riichi_head_dropout=model.riichi_head_dropout),
        state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},**metadata),Path(path))


def load_public_checkpoint(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if (saved.get('format') != PUBLIC_FORMAT or saved.get('action_size') != 86
            or saved.get('aux') is not True or saved.get('feature_schema') != FEATURE_V2
            or saved.get('use_local_patterns') is not True
            or saved.get('public_context') != dict(schema=SCHEMA,tile_channels=TILE_CHANNELS,global_size=GLOBAL_SIZE)):
        raise ValueError('Invalid public checkpoint schema')
    reg=saved.get('regularization')
    if (not isinstance(reg,dict) or set(reg) != {'schema','block_dropout','riichi_head_dropout'}
            or reg['schema'] != REGULARIZATION_SCHEMA):
        raise ValueError('Invalid public checkpoint regularization')
    block,head=(dropout_probability(reg[k]) for k in ('block_dropout','riichi_head_dropout'))
    config=saved.get('config',{})
    if not isinstance(config,dict): raise ValueError('Invalid checkpoint config')
    for key,value in [('block_dropout',block),('riichi_head_dropout',head)]:
        if key in config and config[key] != value: raise ValueError('Public checkpoint/config Dropout mismatch')
    if config.get('public_context_schema',SCHEMA) != SCHEMA:
        raise ValueError('Public checkpoint/config feature mismatch')
    model=PublicContextPolicy(saved['width'],saved['num_layers'],saved['num_heads'],
                              block_dropout=block,riichi_head_dropout=head)
    model.load_state_dict(saved['state_dict'],strict=True)
    return model.eval(),{k:v for k,v in saved.items() if k != 'state_dict'}


def collate_public(items):
    if not items: raise ValueError('Cannot collate empty public batch')
    count=max(len(x.actions) for x in items)
    actions=np.zeros((len(items),count,85),dtype=np.float32)
    mask=np.zeros((len(items),count),dtype=bool)
    for i,x in enumerate(items):
        if x.tiles.shape != (34,TILE_CHANNELS) or x.global_state.shape != (GLOBAL_SIZE,):
            raise ValueError('Invalid encoded public dimensions')
        n=len(x.actions)
        if n == 0 or x.actions.shape != (n,85): raise ValueError('Invalid public candidate list')
        actions[i,:n],mask[i,:n]=x.actions,True
    return tuple(torch.from_numpy(a) for a in (np.stack([x.tiles for x in items]),
                 np.stack([x.global_state for x in items]),actions,mask))


class PublicContextAgent:
    """Explicit opt-in inference; does not alter local_game defaults."""
    def __init__(self, checkpoint):
        from v6_policy import load_checkpoint
        self.model,_=load_checkpoint(checkpoint,expected_format=PUBLIC_FORMAT)

    def choose(self, view):
        x=encode_public(view)
        with torch.inference_mode():
            _,final,_=forward_policy(self.model,collate_public([x]))
        return x.indices[int(final[0].argmax())]
