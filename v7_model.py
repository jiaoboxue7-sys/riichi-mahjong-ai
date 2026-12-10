"""v7 Dual-Stream Causal Event Transformer + Amortized Neural Belief Engine.

Architecture:
  1. Causal Public Event Stream Encoder (Pre-LN Transformer over up to 96 round events,
     explicitly encoding tedashi/tsumogiri, relative actor/target, red tiles, and recency).
  2. Spatial 34-Tile Stream + Event-to-Tile Cross-Attention (every tile token attends
     directly over the full public event history to infer safety, waits, and hand shape).
  3. Opponent Seat-Query Cross-Attention (3 relative opponent tokens attend over both
     the event stream and spatial tile stream).
  4. Unified Multi-Task Heads:
       - System-1 policy logits (with dedicated riichi calibration head)
       - Opponent tenpai probability (3,)
       - Opponent per-tile legal ron wait probability (3, 34)
       - Opponent deal-in severity bucket (3, 6)
       - Tile-ownership multinomial posterior over [opp1, opp2, opp3, wall] (34, 4)
       - Distributional final-rank value (4,) + round score delta value (1,)
"""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from full_policy import local_patterns
from v6_policy import FEATURE_V2, merge_logits, windows
from v7_features import GLOBAL_SIZE, MAX_EVENTS, NUM_EVENT_KINDS, TILE_CHANNELS

V7_MODEL_FORMAT = 'v7-dual-stream-belief-v1'


class PreNormSelfAttnBlock(nn.Module):
    def __init__(self, width, num_heads, dropout=0.1, ffn_mult=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)
        hidden = width * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None, is_causal=False):
        h = self.norm1(x)
        attn_mask = None
        if is_causal:
            L = h.size(1)
            attn_mask = torch.ones((L, L), device=h.device, dtype=torch.bool).triu(1)
        out, _ = self.attn(
            h, h, h,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.drop1(out)
        x = x + self.ffn(self.norm2(x))
        return x


class PreNormCrossAttnBlock(nn.Module):
    def __init__(self, width, num_heads, dropout=0.1, ffn_mult=2):
        super().__init__()
        self.norm_q = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)
        hidden = width * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, q, kv, kv_padding_mask=None):
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.attn(qn, kvn, kvn, key_padding_mask=kv_padding_mask, need_weights=False)
        q = q + self.drop1(out)
        q = q + self.ffn(self.norm2(q))
        return q


class V7DualStreamModel(nn.Module):
    def __init__(
        self,
        width=256,
        event_layers=4,
        spatial_layers=6,
        num_heads=8,
        dropout=0.1,
        ffn_mult=2,
    ):
        super().__init__()
        self.width = width
        self.event_layers_count = event_layers
        self.spatial_layers_count = spatial_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.ffn_mult = ffn_mult

        # --- Global & Spatial Tile Embeddings ---
        self.global_features = nn.Sequential(nn.Linear(GLOBAL_SIZE, width), nn.GELU(), nn.Linear(width, width))
        self.availability_features = nn.Linear(12, width)
        self.tile_features = nn.Linear(TILE_CHANNELS, width)
        self.pattern_features = nn.Linear(9, width)  # local_patterns outputs 9 channels
        self.tile_id = nn.Embedding(34, width)
        self.register_buffer('tile_ids', torch.arange(34), persistent=False)

        # --- Causal Event Stream Embeddings ---
        self.ev_kind_emb = nn.Embedding(NUM_EVENT_KINDS, width, padding_idx=0)
        self.ev_actor_emb = nn.Embedding(5, width)
        self.ev_tile_emb = nn.Embedding(35, width)
        self.ev_red_emb = nn.Embedding(2, width)
        self.ev_tsumogiri_emb = nn.Embedding(2, width)
        self.ev_target_emb = nn.Embedding(5, width)
        self.ev_turn_emb = nn.Embedding(32, width)
        self.ev_pos_emb = nn.Embedding(MAX_EVENTS, width)
        self.ev_recency_emb = nn.Embedding(MAX_EVENTS, width)
        self.register_buffer('ev_positions', torch.arange(MAX_EVENTS), persistent=False)
        self.ev_in_norm = nn.LayerNorm(width)

        self.event_blocks = nn.ModuleList([
            PreNormSelfAttnBlock(width, num_heads, dropout=dropout, ffn_mult=ffn_mult)
            for _ in range(event_layers)
        ])
        self.event_out_norm = nn.LayerNorm(width)

        # --- Spatial Stream with Interleaved Event-to-Tile Cross-Attention ---
        self.spatial_blocks = nn.ModuleList([
            PreNormSelfAttnBlock(width, num_heads, dropout=dropout, ffn_mult=ffn_mult)
            for _ in range(spatial_layers)
        ])
        # Cross-attend to events after layers 1, 3, and the final spatial layer
        self.cross_indices = frozenset({1, 3, spatial_layers - 1})
        self.tile_event_cross = nn.ModuleDict({
            str(i): PreNormCrossAttnBlock(width, num_heads, dropout=dropout, ffn_mult=ffn_mult)
            for i in sorted(self.cross_indices)
        })
        self.spatial_out_norm = nn.LayerNorm(width)

        # --- Seat Queries (3 relative opponents + 1 self summary) ---
        self.seat_queries = nn.Parameter(torch.randn(1, 4, width) * 0.02)
        self.seat_event_cross = PreNormCrossAttnBlock(width, num_heads, dropout=dropout, ffn_mult=ffn_mult)
        self.seat_tile_cross = PreNormCrossAttnBlock(width, num_heads, dropout=dropout, ffn_mult=ffn_mult)
        self.seat_out_norm = nn.LayerNorm(width)

        # --- Head 1: System-1 Policy + Dedicated Riichi Calibration ---
        self.action_features = nn.Sequential(nn.Linear(86, width), nn.GELU())
        # Actor input: [context (2*W) + self_seat (W) + opp_summary (W) + target_consumed (W) + action (W)] -> 6*W
        self.actor = nn.Sequential(
            nn.Linear(6 * width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        self.riichi_head = nn.Sequential(
            nn.Linear(4 * width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )

        # --- Head 2: Opponent Tenpai Probability (3,) ---
        self.tenpai_head = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, 1),
        )

        # --- Head 3: Opponent Per-Tile Legal Ron Wait Probability (3, 34) ---
        self.wait_opp_proj = nn.Linear(width, width)
        self.wait_tile_proj = nn.Linear(width, width)
        self.wait_head = nn.Sequential(
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

        # --- Head 4: Opponent Deal-In Severity Bucket (3, 6) ---
        self.ron_bucket_head = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, 6),
        )

        # --- Head 5: Tile-Ownership Multinomial Posterior [opp1, opp2, opp3, wall] (34, 4) ---
        self.owner_head = nn.Sequential(
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.Linear(width, 4),
        )

        # --- Head 6: Distributional Final-Rank Value (4,) & Round Delta (1,) ---
        self.rank_value_head = nn.Sequential(
            nn.Linear(4 * width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 4),
        )
        self.delta_value_head = nn.Sequential(
            nn.Linear(4 * width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def encode_events(self, events, event_mask):
        """Encode (B, L, 7) uint8/long event tokens with causal self-attention."""
        B, L, _ = events.shape
        lengths = event_mask.long().sum(dim=1).clamp(min=1)  # (B,)
        pos = self.ev_positions[:L].unsqueeze(0).expand(B, L)
        recency = (lengths.unsqueeze(1) - 1 - pos).clamp(0, MAX_EVENTS - 1)

        x = (
            self.ev_kind_emb(events[:, :, 0])
            + self.ev_actor_emb(events[:, :, 1])
            + self.ev_tile_emb(events[:, :, 2])
            + self.ev_red_emb(events[:, :, 3])
            + self.ev_tsumogiri_emb(events[:, :, 4])
            + self.ev_target_emb(events[:, :, 5])
            + self.ev_turn_emb(events[:, :, 6])
            + self.ev_pos_emb(pos)
            + self.ev_recency_emb(recency)
        )
        x = self.ev_in_norm(x)

        # Ensure at least token 0 is unmasked to avoid all-inf attention rows on empty streams
        safe_valid = event_mask.clone()
        empty_rows = ~safe_valid.any(dim=1)
        if empty_rows.any():
            safe_valid[empty_rows, 0] = True
        pad_mask = ~safe_valid  # True = ignored by PyTorch MHA

        for blk in self.event_blocks:
            x = blk(x, key_padding_mask=pad_mask, is_causal=True)
        x = self.event_out_norm(x)
        return x, pad_mask

    def forward(self, tiles, global_state, events, event_mask, actions, action_mask):
        """Forward pass returning a dict of all policy, belief, and value outputs."""
        present, _opportunity, _ = windows(actions, action_mask, schema=FEATURE_V2)
        B = tiles.size(0)
        actions_clean = actions.masked_fill(~action_mask[:, :, None], 0.0)

        # 1. Encode causal event stream
        h_ev, ev_pad_mask = self.encode_events(events, event_mask)

        # 2. Encode spatial 34-tile stream with interleaved event cross-attention
        g = self.global_features(global_state) + self.availability_features(present.to(tiles.dtype))
        h_tile = (
            self.tile_features(tiles)
            + self.pattern_features(local_patterns(tiles[:, :, :20]))
            + self.tile_id(self.tile_ids).unsqueeze(0)
            + g.unsqueeze(1)
        )
        for idx, blk in enumerate(self.spatial_blocks):
            h_tile = blk(h_tile)
            if idx in self.cross_indices:
                h_tile = self.tile_event_cross[str(idx)](h_tile, h_ev, kv_padding_mask=ev_pad_mask)
        h_tile = self.spatial_out_norm(h_tile)  # (B, 34, W)

        # 3. Seat-query cross-attention (self + 3 relative opponents)
        q_seat = self.seat_queries.expand(B, -1, -1) + g.unsqueeze(1)
        q_seat = self.seat_event_cross(q_seat, h_ev, kv_padding_mask=ev_pad_mask)
        q_seat = self.seat_tile_cross(q_seat, h_tile)
        q_seat = self.seat_out_norm(q_seat)  # (B, 4, W)
        self_seat = q_seat[:, 0]             # (B, W)
        opp_seats = q_seat[:, 1:]            # (B, 3, W)
        opp_pool = opp_seats.mean(dim=1)     # (B, W)

        # 4. System-1 Policy & Riichi Head
        board_context = torch.cat((h_tile.mean(dim=1), g, self_seat, opp_pool), dim=-1)  # (B, 4*W)
        target_emb = actions_clean[:, :, 12:46] @ h_tile
        consumed_emb = actions_clean[:, :, 47:81] @ h_tile
        act_emb = self.action_features(actions_clean)
        actor_in = torch.cat((
            board_context.unsqueeze(1).expand(-1, actions.size(1), -1),
            target_emb + consumed_emb,
            act_emb,
        ), dim=-1)
        base_logits = self.actor(actor_in).squeeze(-1)
        riichi_logit = self.riichi_head(board_context).squeeze(-1)
        policy_logits = merge_logits(base_logits, riichi_logit, actions_clean, action_mask, schema=FEATURE_V2)

        # 5. Belief Engine Heads
        tenpai_logits = self.tenpai_head(opp_seats).squeeze(-1)     # (B, 3)
        ron_bucket_logits = self.ron_bucket_head(opp_seats)         # (B, 3, 6)

        opp_p = self.wait_opp_proj(opp_seats).unsqueeze(2).expand(-1, -1, 34, -1)
        tile_p = self.wait_tile_proj(h_tile).unsqueeze(1).expand(-1, 3, -1, -1)
        wait_pair = torch.cat((opp_p * tile_p, opp_p + tile_p), dim=-1)
        wait_logits = self.wait_head(wait_pair).squeeze(-1)         # (B, 3, 34)

        owner_in = torch.cat((h_tile, opp_pool.unsqueeze(1).expand(-1, 34, -1)), dim=-1)
        owner_logits = self.owner_head(owner_in)                    # (B, 34, 4)

        # 6. Value Heads
        rank_logits = self.rank_value_head(board_context)           # (B, 4)
        delta_pred = self.delta_value_head(board_context).squeeze(-1)  # (B,)

        return {
            'policy_logits': policy_logits,
            'base_logits': base_logits.masked_fill(~action_mask, -torch.inf),
            'riichi_logit': riichi_logit,
            'tenpai_logits': tenpai_logits,
            'wait_logits': wait_logits,
            'ron_bucket_logits': ron_bucket_logits,
            'owner_logits': owner_logits,
            'rank_logits': rank_logits,
            'delta_pred': delta_pred,
        }


def compute_v7_losses(out, batch, *, weights=None):
    """Joint multi-task loss for System-1 policy + Belief Engine + Value Heads."""
    w = {
        'policy': 1.0,
        'tenpai': 0.5,
        'wait': 10.0,
        'ron_bucket': 0.3,
        'owner': 0.5,
        'rank': 0.25,
        'delta': 0.1,
    }
    if weights:
        w.update(weights)

    # 1. Policy cross-entropy
    loss_policy = F.cross_entropy(out['policy_logits'], batch['labels'])

    # 2. Opponent tenpai BCE (strictly proper scoring rule -> calibrated probability)
    loss_tenpai = F.binary_cross_entropy_with_logits(out['tenpai_logits'], batch['opp_tenpai'])

    # 3. Per-tile legal ron wait BCE (unweighted proper scoring rule; scaled by w['wait'])
    loss_wait = F.binary_cross_entropy_with_logits(out['wait_logits'], batch['opp_ron_waits'])

    # 4. Deal-in severity bucket CE
    loss_bucket = F.cross_entropy(
        out['ron_bucket_logits'].reshape(-1, 6),
        batch['opp_ron_bucket'].reshape(-1),
    )

    # 5. Tile-ownership multinomial NLL over [opp1, opp2, opp3, wall]
    # Visible tile count is stored in tiles[:, :, 20] = visible / 4
    visible_counts = torch.round(batch['tiles'][:, :, 20] * 4.0).clamp(0, 4)
    unknown_counts = (4.0 - visible_counts).clamp(min=0.0)  # (B, 34)
    opp_counts = batch['opp_hand_counts'].to(unknown_counts.dtype)  # (B, 3, 34)
    wall_counts = (unknown_counts - opp_counts.sum(dim=1)).clamp(min=0.0)  # (B, 34)
    # Target counts shape: (B, 34, 4)
    target_counts = torch.cat((opp_counts.transpose(1, 2), wall_counts.unsqueeze(-1)), dim=-1)
    log_probs = F.log_softmax(out['owner_logits'], dim=-1)
    total_unknown = target_counts.sum().clamp(min=1.0)
    loss_owner = -(target_counts * log_probs).sum() / total_unknown

    # 6. Distributional final-rank value CE & round delta Huber
    loss_rank = F.cross_entropy(out['rank_logits'], batch['final_ranks'])
    loss_delta = F.smooth_l1_loss(out['delta_pred'], batch['round_deltas'])

    total = (
        w['policy'] * loss_policy
        + w['tenpai'] * loss_tenpai
        + w['wait'] * loss_wait
        + w['ron_bucket'] * loss_bucket
        + w['owner'] * loss_owner
        + w['rank'] * loss_rank
        + w['delta'] * loss_delta
    )
    metrics = {
        'loss': float(total.detach()),
        'policy': float(loss_policy.detach()),
        'tenpai': float(loss_tenpai.detach()),
        'wait': float(loss_wait.detach()),
        'bucket': float(loss_bucket.detach()),
        'owner': float(loss_owner.detach()),
        'rank': float(loss_rank.detach()),
        'delta': float(loss_delta.detach()),
        'top1': float((out['policy_logits'].argmax(dim=-1) == batch['labels']).float().mean().detach()),
    }
    return total, metrics


def save_v7_checkpoint(model, path, **metadata):
    torch.save({
        'format': V7_MODEL_FORMAT,
        'config': {
            'width': model.width,
            'event_layers': model.event_layers_count,
            'spatial_layers': model.spatial_layers_count,
            'num_heads': model.num_heads,
            'dropout': model.dropout,
            'ffn_mult': model.ffn_mult,
        },
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        **metadata,
    }, Path(path))


def load_v7_checkpoint(path, map_location='cpu'):
    saved = torch.load(path, map_location=map_location, weights_only=True)
    if saved.get('format') != V7_MODEL_FORMAT:
        raise ValueError(f'Unexpected checkpoint format: {saved.get("format")}')
    model = V7DualStreamModel(**saved['config'])
    model.load_state_dict(saved['state_dict'], strict=True)
    return model.to(map_location).eval(), {k: v for k, v in saved.items() if k != 'state_dict'}
