"""Versioned v6 observable features and actor; reuses the v1 Transformer.

No label enters derive_actions or forward. No critic is instantiated in the
saved v2 model. Old-recipe actors retain the v1 critic, frozen and excluded.
"""
from pathlib import Path
import math
from numbers import Real

import torch
from torch import nn

from full_policy import FullGamePolicy, FullPolicyAgent, FORMAT as V1, local_patterns

FORMAT = 'full-policy-v2'
PUBLIC_FORMAT = 'full-policy-v3-public-context'
FEATURE_V1 = 'ordered-actions-85-v1'
FEATURE_V2 = 'ordered-actions-86-decline-v2'
REGULARIZATION_SCHEMA = 'v6-dropout-v1'


def dropout_probability(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError('Dropout probability must be a finite number in [0, 1)')
    return float(value)


def validate_actions(actions, mask, *, schema):
    size = {FEATURE_V1: 85, FEATURE_V2: 86}.get(schema)
    if size is None or actions.ndim != 3 or actions.shape[-1] != size:
        raise ValueError('Explicit action schema/feature dimension mismatch')
    if (mask.dtype != torch.bool or mask.shape != actions.shape[:2]
            or len(actions) == 0 or not mask.any(-1).all()):
        raise ValueError('Each row needs at least one valid candidate and a boolean mask')
    valid = actions[mask]
    if not torch.isfinite(valid).all():
        raise ValueError('Nonfinite valid candidate features')
    types = valid[:, :12]
    if not (((types == 0) | (types == 1)).all() and (types.sum(-1) == 1).all()):
        raise ValueError('Candidate kinds must be one-hot in KINDS order')


def windows(actions, mask, *, schema):
    validate_actions(actions, mask, schema=schema)
    present = ((actions[:, :, :12] == 1) & mask[:, :, None]).any(1)
    return present, present[:, 0] & present[:, 5], present[:, 7] & (present[:, 1] | present[:, 2])


def derive_actions(actions, mask, *, source_schema, target_schema):
    """Pure, label-free 85 -> 86 conversion; padding becomes exactly zero."""
    if source_schema != FEATURE_V1 or target_schema != FEATURE_V2:
        raise ValueError('derive_actions requires explicit 85 -> 86 schemas')
    present, opportunity, _ = windows(actions, mask, schema=source_schema)
    raw = actions.masked_fill(~mask[:, :, None], 0)
    decline = opportunity[:, None] & mask & (raw[:, :, 0] == 1)
    return torch.cat((raw, decline[:, :, None].to(raw.dtype)), -1), present.to(raw.dtype)


def merge_logits(base_logits, r, actions, mask, *, schema):
    if schema != FEATURE_V2:
        raise ValueError('Merge requires the v2 feature schema')
    _, opportunity, _ = windows(actions, mask, schema=schema)
    if base_logits.shape != mask.shape or r.shape != (len(mask),):
        raise ValueError('Invalid logits shape')
    if not torch.isfinite(base_logits[mask]).all() or not torch.isfinite(r).all():
        raise ValueError('Nonfinite valid logits or riichi logit')
    sign = (actions[:, :, 5] - actions[:, :, 0]).masked_fill(~mask, 0)
    result = base_logits + opportunity[:, None] * sign * (r[:, None] / 2)
    if not torch.isfinite(result[mask]).all():
        raise ValueError('Nonfinite merged logits')
    return result.masked_fill(~mask, -torch.inf)


class V6Policy(FullGamePolicy):
    tile_channels = 20
    global_size = 32
    def __init__(self, width=256, num_layers=8, num_heads=8, *,
                 block_dropout=0., riichi_head_dropout=0.):
        if width < 1:
            raise ValueError('width must be positive')
        self.block_dropout = dropout_probability(block_dropout)
        self.riichi_head_dropout = dropout_probability(riichi_head_dropout)
        super().__init__(width, True, num_layers, num_heads)
        del self.critic
        # Existing attention/FFN/residual Dropout modules: no new weights or RNG
        # consumption during initialization; old state_dict keys stay identical.
        for module in self.block.modules():
            if isinstance(module, nn.Dropout):
                module.p = self.block_dropout
        self.action_size = 86
        self.action_features = nn.Sequential(nn.Linear(86, width), nn.GELU())
        self.availability_features = nn.Linear(12, width)
        self.riichi_head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        self.riichi_dropout = nn.Dropout(self.riichi_head_dropout)

    def forward(self, tiles, global_state, actions, mask):
        present, opportunity, _ = windows(actions, mask, schema=FEATURE_V2)
        expected = opportunity[:, None] & mask & (actions[:, :, 0] == 1)
        if not torch.equal(actions[:, :, 85].masked_fill(~mask, 0), expected.to(actions.dtype)):
            raise ValueError('Invalid derived decline feature')
        if (tiles.shape != (len(actions), 34, self.tile_channels)
                or global_state.shape != (len(actions), self.global_size)):
            raise ValueError('Invalid observable state dimensions')
        if not torch.isfinite(tiles).all() or not torch.isfinite(global_state).all():
            raise ValueError('Nonfinite observable state')
        actions = actions.masked_fill(~mask[:, :, None], 0)
        g = self.global_features(global_state) + self.availability_features(present.to(tiles.dtype))
        embedded = (self.tile_features(tiles) + self.tile_id(self.tile_ids) + g[:, None]
                    + self.pattern_features(local_patterns(tiles)))
        h = self.norm(self.block(embedded))
        context = torch.cat((h.mean(1), g), -1)
        target = actions[:, :, 12:46] @ h
        consumed = actions[:, :, 47:81] @ h
        features = torch.cat((context[:, None].expand(-1, actions.shape[1], -1),
                              target + consumed, self.action_features(actions)), -1)
        base = self.actor(features).squeeze(-1)
        riichi_hidden = self.riichi_head[1](self.riichi_head[0](context))
        r = self.riichi_head[2](self.riichi_dropout(riichi_hidden)).squeeze(-1)
        final = merge_logits(base, r, actions, mask, schema=FEATURE_V2)
        return base.masked_fill(~mask, -torch.inf), final, r


def make_model(recipe, width, layers, heads, *, block_dropout=0., riichi_head_dropout=0.):
    if recipe == 'new':
        return V6Policy(width, layers, heads, block_dropout=block_dropout,
                        riichi_head_dropout=riichi_head_dropout)
    if recipe != 'old':
        raise ValueError('recipe must be old or new')
    if dropout_probability(block_dropout) or dropout_probability(riichi_head_dropout):
        raise ValueError('The legacy old recipe does not accept v6 Dropout settings')
    model = FullGamePolicy(width, True, layers, heads)
    model.critic.requires_grad_(False)
    return model


def forward_policy(model, inputs):
    """Both arms consume the same raw 85-d array batch; v2 derives after augmentation."""
    tiles, state, actions, mask = inputs
    validate_actions(actions, mask, schema=FEATURE_V1)
    if isinstance(model, V6Policy):
        upgraded, _ = derive_actions(actions, mask, source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        base, final, r = model(tiles, state, upgraded, mask)
        return base, final, r
    logits, _ = model(*inputs)
    if not torch.isfinite(logits[mask]).all():
        raise ValueError('Nonfinite old-policy logits')
    return logits, logits, logits.new_zeros(len(logits))


def parameter_counts(model):
    return {'total': sum(p.numel() for p in model.parameters()),
            'optimizer': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'critic': 'absent' if isinstance(model, V6Policy) else 'frozen, excluded from optimizer/loss/decision'}


def save_checkpoint(model, path, **metadata):
    if getattr(model, 'checkpoint_format', None) == PUBLIC_FORMAT:
        from v6_public_policy import save_public_checkpoint
        return save_public_checkpoint(model, path, **metadata)
    if not isinstance(model, V6Policy):
        from full_policy import save_policy
        save_policy(model, path, **metadata)
        return
    reserved = {'format', 'width', 'num_layers', 'num_heads', 'action_size', 'aux',
                'feature_schema', 'use_local_patterns', 'state_dict', 'regularization'}
    if reserved.intersection(metadata):
        raise ValueError('Metadata cannot replace checkpoint schema')
    torch.save(dict(format=FORMAT, width=model.width, num_layers=model.num_layers,
                    num_heads=model.num_heads, action_size=86, aux=True,
                    feature_schema=FEATURE_V2, use_local_patterns=True,
                    regularization=dict(schema=REGULARIZATION_SCHEMA, block_dropout=model.block_dropout,
                                        riichi_head_dropout=model.riichi_head_dropout),
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    **metadata), Path(path))


def load_checkpoint(path, *, expected_format, expected_sha256=None):
    from v4_statistics import sha256
    if expected_sha256 is not None and sha256(path) != expected_sha256:
        raise ValueError('Checkpoint SHA256 mismatch; original preserved')
    if expected_format == PUBLIC_FORMAT:
        from v6_public_policy import load_public_checkpoint
        return load_public_checkpoint(path)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('format') != expected_format:
        raise ValueError('Checkpoint schema mismatch')
    if expected_format == V1:
        model = FullPolicyAgent(checkpoint=path).model
        model.critic.requires_grad_(False)
    elif expected_format == FORMAT:
        if (saved.get('action_size') != 86 or saved.get('aux') is not True
                or saved.get('feature_schema') != FEATURE_V2 or saved.get('use_local_patterns') is not True):
            raise ValueError('Invalid v2 checkpoint feature schema')
        config = saved.get('config', {})
        if not isinstance(config, dict):
            raise ValueError('Invalid checkpoint config')
        regularization = saved.get('regularization')
        if 'regularization' not in saved:
            # Before this extension, all v2 checkpoints had exactly p=0.
            if (config.get('profile') == 'dropout010' or config.get('block_dropout', 0)
                    or config.get('riichi_head_dropout', 0) or config.get('dropout', 0)):
                raise ValueError('Dropout checkpoint is missing its regularization schema')
            block_dropout = riichi_head_dropout = 0.
        else:
            if (not isinstance(regularization, dict)
                    or set(regularization) != {'schema', 'block_dropout', 'riichi_head_dropout'}
                    or regularization['schema'] != REGULARIZATION_SCHEMA):
                raise ValueError('Invalid checkpoint regularization schema')
            block_dropout = dropout_probability(regularization['block_dropout'])
            riichi_head_dropout = dropout_probability(regularization['riichi_head_dropout'])
            for key, value in [('block_dropout', block_dropout), ('riichi_head_dropout', riichi_head_dropout)]:
                if key in config and config[key] != value:
                    raise ValueError('Checkpoint regularization/config mismatch')
        if config.get('profile') == 'dropout010' and (block_dropout, riichi_head_dropout) != (.1, .1):
            raise ValueError('dropout010 checkpoint must have both Dropout probabilities set to 0.1')
        model = V6Policy(saved['width'], saved['num_layers'], saved['num_heads'],
                         block_dropout=block_dropout, riichi_head_dropout=riichi_head_dropout)
        model.load_state_dict(saved['state_dict'], strict=True)
    else:
        raise ValueError('Unsupported checkpoint schema')
    return model.eval(), {k: v for k, v in saved.items() if k != 'state_dict'}


class V6Agent:
    """Optional explicit v2 inference; does not change local_game defaults/list."""
    def __init__(self, checkpoint):
        self.model, _ = load_checkpoint(checkpoint, expected_format=FORMAT)

    def choose(self, view):
        from full_policy import encode, collate
        encoded = encode(view)
        with torch.inference_mode():
            _, final, _ = forward_policy(self.model, collate([encoded]))
        return encoded.indices[int(final[0].argmax())]
