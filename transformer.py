"""Mahjong discard Transformer, built from basic PyTorch tensor operations.

Input: (..., 34) counts in [0, 4]. Output: (..., 34) raw discard logits.
Each tile TYPE is a token, including absent types (count zero is information).
No positional embedding is needed: tile identity is explicitly embedded.
Apply mask_illegal_discards to either this model or the MLP before loss/predict.
"""

import math

import torch
from torch import nn


class TileEmbedding(nn.Module):
    def __init__(self, d_model=32):
        super().__init__()
        self.tile = nn.Embedding(34, d_model)
        self.count = nn.Embedding(5, d_model)
        self.register_buffer("tile_ids", torch.arange(34), persistent=False)

    def forward(self, counts):
        return self.tile(self.tile_ids) + self.count(counts.long())


class MultiHeadSelfAttention(nn.Module):
    """Explicit Q/K/V projections, scaled dot products, softmax and head merge."""

    def __init__(self, d_model=32, num_heads=4, dropout=0.0):
        super().__init__()
        if num_heads <= 0 or d_model <= 0 or d_model % num_heads:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        context = (weights @ v).transpose(1, 2).contiguous().reshape(batch, length, width)
        return self.output(context)


class TransformerBlock(nn.Module):
    def __init__(self, d_model=32, num_heads=4, dim_feedforward=128, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm1(x)))
        return x + self.dropout(self.feedforward(self.norm2(x)))


class MahjongTransformer(nn.Module):
    def __init__(self, d_model=32, num_heads=4, num_layers=1,
                 dim_feedforward=128, dropout=0.0):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.embedding = TileEmbedding(d_model)
        self.blocks = nn.Sequential(*[
            TransformerBlock(d_model, num_heads, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.discard_head = nn.Linear(d_model, 1)

    def forward(self, counts):
        if counts.ndim not in (1, 2) or counts.shape[-1] != 34:
            raise ValueError("Expected counts of shape (34,) or (batch, 34)")
        if not torch.isfinite(counts).all() or ((counts < 0) | (counts > 4)).any():
            raise ValueError("Tile counts must be finite and in [0, 4]")
        if (counts != counts.long()).any():
            raise ValueError("Tile counts must be integers")
        single = counts.ndim == 1
        if single:
            counts = counts.unsqueeze(0)
        hidden = self.blocks(self.embedding(counts))
        logits = self.discard_head(self.norm(hidden)).squeeze(-1)
        return logits.squeeze(0) if single else logits


def mask_illegal_discards(logits, counts):
    if logits.shape != counts.shape:
        raise ValueError("Logits and counts must have identical shapes")
    if not (counts > 0).any(dim=-1).all():
        raise ValueError("Cannot discard from an empty hand")
    return logits.masked_fill(counts == 0, float("-inf"))
