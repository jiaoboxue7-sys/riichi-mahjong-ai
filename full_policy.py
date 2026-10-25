"""Observable-board Transformer actor/critic for EVERY legal action.

No shanten calculation, privileged hand, wall or fixed win/call/riichi helper.
Physical copies with identical meaning are collapsed before sampling.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from env_adapter import RED_TILES
from transformer import TransformerBlock

KINDS = ('discard', 'chi', 'pon', 'daiminkan', 'ron', 'riichi', 'tsumo',
         'pass', 'ankan', 'kakan', 'kyushu_kyuhai', 'kita')
CHANNELS, GLOBAL_SIZE, ACTION_SIZE = 20, 32, 85
FORMAT = 'full-policy-v1'


@dataclass
class Encoded:
    tiles: np.ndarray
    global_state: np.ndarray
    actions: np.ndarray
    indices: tuple[int, ...]


def action_features(action, drawn_tile):
    f = np.zeros(ACTION_SIZE, dtype=np.float32)
    f[KINDS.index(action.kind)] = 1
    tile_type = 34 if action.tile is None else action.tile // 4
    f[12 + tile_type] = 1
    for tile in action.consume_tiles:
        f[47 + tile // 4] += .25
    f[81] = action.tile in RED_TILES
    f[82] = action.tile is not None and action.tile == drawn_tile
    f[83] = sum(t in RED_TILES for t in action.consume_tiles) / 3
    f[84] = len(action.consume_tiles) / 4
    return f


def encode(view):
    """34 tile-type tokens x 20 public/own channels; seats relative to actor."""
    tiles = np.zeros((34, CHANNELS), dtype=np.float32)
    tiles[:, 0] = np.asarray(view.counts) / 4
    for tile in view.hand:
        tiles[tile // 4, 1] += tile in RED_TILES
    if view.drawn_tile is not None:
        tiles[view.drawn_tile // 4, 2] = 1
    for tile in view.dora_indicators:
        tiles[tile // 4, 3] += .25
    order = [(view.player_id + i) % 4 for i in range(4)]
    g = np.zeros(GLOBAL_SIZE, dtype=np.float32)
    for relative, pid in enumerate(order):
        river = view.discards[pid]
        for pos, tile in enumerate(river):
            tiles[tile // 4, 4 + relative] += .25
            tiles[tile // 4, 16 + relative] = (pos + 1) / max(1, len(river))
        for meld in view.melds[pid]:
            for tile in meld:
                tiles[tile // 4, 8 + relative] += .25
        if river:
            tiles[river[-1] // 4, 12 + relative] = 1
        g[relative] = view.scores[pid] / 50000
        g[4 + relative] = view.riichi_declared[pid]
        g[8 + relative] = pid == view.oya
        g[25 + relative] = len(river) / 24
    g[12 + min(3, view.round_wind)] = 1
    g[16 + (view.player_id - view.oya) % 4] = 1
    g[20:25] = (view.honba / 10, view.riichi_sticks / 10,
                len(view.hand) / 14, len(view.melds[view.player_id]) / 4,
                max(map(len, view.discards)) / 24)
    g[29:32] = (view.drawn_tile is not None,
                sum(map(len, view.discards)) / 80, 1)
    actions, indices, seen = [], [], set()
    for i, candidate in enumerate(view.candidates):
        f = action_features(candidate, view.drawn_tile)
        key = f.tobytes()
        if key not in seen:
            seen.add(key)
            actions.append(f)
            indices.append(i)
    return Encoded(tiles, g, np.stack(actions), tuple(indices))


def collate(items):
    count = max(len(x.actions) for x in items)
    feature_size = items[0].actions.shape[1]
    if any(x.actions.shape[1] != feature_size for x in items):
        raise ValueError('Cannot mix policy feature schemas in one batch')
    actions = np.zeros((len(items), count, feature_size), dtype=np.float32)
    mask = np.zeros((len(items), count), dtype=bool)
    for i, x in enumerate(items):
        actions[i, :len(x.actions)] = x.actions
        mask[i, :len(x.actions)] = True
    return (torch.from_numpy(np.stack([x.tiles for x in items])),
            torch.from_numpy(np.stack([x.global_state for x in items])),
            torch.from_numpy(actions), torch.from_numpy(mask))


def local_patterns(tiles):
    """Observable structure only: suited +/-2 neighbors and duplicate counts.

    Suit borders and honors are never treated as neighboring number tiles.
    This computes neither shanten nor the value of a discard.
    """
    own = tiles[:, :, 0] * 4
    neighbors = tiles.new_zeros((len(tiles), 34, 5))
    suited = own[:, :27].reshape(-1, 3, 9)
    neighbors[:, :27] = F.pad(suited, (2, 2)).unfold(-1, 5, 1).reshape(-1, 27, 5) / 4
    neighbors[:, 27:, 2] = own[:, 27:] / 4
    duplicates = torch.stack((own >= 2, own >= 3, own >= 4), -1).to(tiles.dtype)
    is_suited = tiles.new_zeros((len(tiles), 34, 1))
    is_suited[:, :27] = 1
    return torch.cat((neighbors, duplicates, is_suited), -1)


class FullGamePolicy(nn.Module):
    def __init__(self, width=32, use_local_patterns=False, num_layers=1, num_heads=4):
        super().__init__()
        if num_layers < 1:
            raise ValueError('num_layers must be positive')
        if num_heads < 1 or width % num_heads:
            raise ValueError('num_heads must be positive and divide width')
        self.width = width
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.use_local_patterns = use_local_patterns
        self.tile_id = nn.Embedding(34, width)
        self.tile_features = nn.Linear(CHANNELS, width)
        self.global_features = nn.Linear(GLOBAL_SIZE, width)
        if use_local_patterns:
            self.pattern_features = nn.Sequential(nn.Linear(9, width), nn.GELU(), nn.Linear(width, width))
        # One block stays a bare module so v1-v3 checkpoints keep their key names.
        blocks = [TransformerBlock(width, num_heads, width * 2) for _ in range(num_layers)]
        self.block = blocks[0] if num_layers == 1 else nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(width)
        self.action_features = nn.Sequential(nn.Linear(ACTION_SIZE, width), nn.GELU())
        self.actor = nn.Sequential(nn.Linear(width * 4, width), nn.GELU(), nn.Linear(width, 1))
        self.critic = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))
        self.register_buffer('tile_ids', torch.arange(34), persistent=False)

    def forward(self, tiles, global_state, actions, mask):
        # [B,34,20] -> [B,34,D]; all tokens can attend to one another.
        g = self.global_features(global_state)
        embedded = self.tile_features(tiles) + self.tile_id(self.tile_ids) + g[:, None]
        if self.use_local_patterns:
            embedded = embedded + self.pattern_features(local_patterns(tiles))
        h = self.norm(self.block(embedded))
        pooled = h.mean(1)
        # Candidate's target tile and consumed tiles retrieve contextual vectors.
        target = actions[:, :, 12:46] @ h
        consumed = actions[:, :, 47:81] @ h
        context = torch.cat((pooled, g), -1)
        state = context[:, None].expand(-1, actions.shape[1], -1)
        features = torch.cat((state, target + consumed, self.action_features(actions)), -1)
        logits = self.actor(features).squeeze(-1).masked_fill(~mask, -torch.inf)
        value = torch.sigmoid(self.critic(context).squeeze(-1))
        return logits, value


class FullPolicyAgent:
    def __init__(self, model=None, checkpoint=None):
        if checkpoint is not None:
            saved = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
            if saved['format'] != FORMAT:
                raise ValueError('Unsupported policy checkpoint')
            model = FullGamePolicy(saved['width'], saved.get('use_local_patterns', False),
                                   saved.get('num_layers', 1), saved.get('num_heads', 4))
            model.load_state_dict(saved['state_dict'])
        if model is None:
            raise ValueError('Provide model or checkpoint')
        self.model = model.eval()

    def choose(self, view):
        encoded = encode(view)
        if len(encoded.indices) == 1:
            return encoded.indices[0]
        with torch.inference_mode():
            logits, _ = self.model(*collate([encoded]))
        return encoded.indices[int(logits[0].argmax())]


def save_policy(model, path, **metadata):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({'format': FORMAT, 'width': model.width,
                'use_local_patterns': model.use_local_patterns,
                'num_layers': model.num_layers, 'num_heads': model.num_heads,
                'state_dict': state, **metadata}, path)
