"""v8 High-Throughput Zero-Leakage Inference Engine (System-1 & Batched Leaf Value).

Eliminates the two dominant bottlenecks identified in Phase-0 Kineto profiling of
``V7System1Agent`` / ``V7DualStreamModel``:
  1. 16 synchronous GPU->CPU round-trips per forward pass (from repeated
     ``validate_actions``, ``isfinite().all()``, ``empty_rows.any()``, and 7 separate
     ``.cpu().numpy()`` / ``.item()`` transfers), which previously blocked CUDA
     stream capture and added ~3.5 ms of host-device stalls.
  2. ~508 small eager kernel launches per ``B=1`` forward (~10.3 ms of Python/CUDA
     dispatch overhead on top of only 1.32 ms of actual GPU execution), eliminated
     via fused ``F.scaled_dot_product_attention``, static-shape ``torch.cuda.CUDAGraph``
     capture, a single packed 288-float pinned D2H output transfer, and a dedicated
     ``forward_value_only`` subgraph for search leaf batches.

Strict invariants:
  - Zero modifications to ``v6_policy.py``, ``v7_model.py``, or ``v7_features.py``.
  - Loads existing ``V7DualStreamModel`` checkpoints and ``.calibration.json`` losslessly.
  - Strict zero-leakage: consumes ONLY ``DecisionView`` and whitelisted public events.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from env_adapter import RED_TILES, public_history
from full_policy import local_patterns
from v7_agent import V7DecisionInfo
from v7_calibrate import resolve_calibration
from v7_features import (
    EVENT_DIM,
    EVENT_KIND_MAP,
    GLOBAL_SIZE,
    MAX_EVENTS,
    TILE_CHANNELS,
    V7Encoded,
    defense_spatial_channels,
    encode_public,
    encode_public_events_abs,
    parse_public_pai,
    relativize_events,
)
from v7_model import V7DualStreamModel, load_v7_checkpoint

DEFAULT_ACTION_CAP = 24
DEFAULT_LEAF_BUCKETS = (8, 16, 32, 48, 64, 96, 128)
_ALLOWED_PUBLIC_EVENTS = frozenset({
    'start_kyoku', 'tsumo', 'dahai', 'reach', 'reach_accepted',
    'chi', 'pon', 'daiminkan', 'ankan', 'kakan', 'dora',
})


def derive_actions_cpu_v2(actions_v1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-GPU-sync CPU equivalent of ``v6_policy.derive_actions`` (85 -> 86) + ``present[12]``.

    Returns:
      actions_v2: (N, 86) float32
      present:    (12,) float32 binary indicator of available action kinds
    """
    n = len(actions_v1)
    if n == 0:
        raise ValueError('Decision state must have at least one legal candidate')
    types = actions_v1[:, :12]
    present_bool = (types == 1.0).any(axis=0)
    opportunity = bool(present_bool[0] and present_bool[5])
    out = np.empty((n, 86), dtype=np.float32)
    out[:, :85] = actions_v1
    if opportunity:
        out[:, 85] = (actions_v1[:, 0] == 1.0).astype(np.float32)
    else:
        out[:, 85] = 0.0
    return out, present_bool.astype(np.float32)


class IncrementalPublicEventCache:
    """Zero-leakage incremental encoder for a growing ``mjai_log`` within a match.

    Strictly applies the exact same whitelist as ``env_adapter.public_history``
    (never reads ``tehais``, ``ura_markers``, or opponent ``tsumo`` tile identities).
    Detects new rounds and compares the complete encoded public prefix before reuse.
    This also handles branch edits with identical lengths and end events.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self._kyoku_start_idx: int = -1
        self._cursor: int = 0
        self._public_prefix = ()
        self._abs_rows: list[tuple[int, int, int, int, int, int, int]] = []
        self._discard_count: int = 0

    @staticmethod
    def _event_signature(ev: dict) -> tuple | None:
        # Keep only exact inputs used by the public event encoder, never raw
        # dicts or identities from concealed draws, even for the acting player.
        kind = ev.get('type')
        if kind not in _ALLOWED_PUBLIC_EVENTS:
            return None
        pai = (ev.get('dora_marker') if kind in ('start_kyoku', 'dora')
               else (ev.get('pai') if kind not in ('tsumo', 'reach', 'reach_accepted') else None))
        return (kind, ev.get('actor', -1), ev.get('target', -1), pai,
                bool(ev.get('tsumogiri', False)) if kind == 'dahai' else False)

    def _append_raw_event(self, e: dict):
        kind = e.get('type')
        if kind not in _ALLOWED_PUBLIC_EVENTS:
            return
        kind_id = EVENT_KIND_MAP.get(kind)
        if kind_id is None:
            return
        pai = (e.get('dora_marker') if kind in ('start_kyoku', 'dora')
               else (e.get('pai') if kind not in ('tsumo', 'reach', 'reach_accepted') else None))
        tt, is_red = parse_public_pai(pai)
        actor = e.get('actor', -1)
        target = e.get('target', -1)
        abs_actor = int(actor) if actor is not None and 0 <= int(actor) < 4 else 4
        abs_target = int(target) if target is not None and 0 <= int(target) < 4 else 4
        turn_bucket = min(31, self._discard_count // 3)
        self._abs_rows.append((
            kind_id,
            abs_actor,
            tt,
            is_red,
            int(bool(e.get('tsumogiri', False))) if kind_id == 2 else 0,
            abs_target,
            turn_bucket,
        ))
        if kind_id == 2:
            self._discard_count += 1

    def encode_abs_events(self, mjai_log) -> np.ndarray:
        if not mjai_log:
            self.reset()
            return np.zeros((0, EVENT_DIM), dtype=np.uint8)

        n = len(mjai_log)
        start = next((idx for idx in range(n - 1, -1, -1)
                      if mjai_log[idx].get('type') == 'start_kyoku'), 0)
        suffix = mjai_log[start:]
        signature = tuple(self._event_signature(event) for event in suffix)
        old_len = len(self._public_prefix)
        can_extend = (start == self._kyoku_start_idx
                      and len(signature) >= old_len
                      and signature[:old_len] == self._public_prefix)
        if not can_extend:
            self._abs_rows = []
            self._discard_count = 0
            old_len = 0
        for event in suffix[old_len:]:
            self._append_raw_event(event)
        self._kyoku_start_idx = start
        self._cursor = n
        self._public_prefix = signature

        if not self._abs_rows:
            return np.zeros((0, EVENT_DIM), dtype=np.uint8)
        return np.asarray(self._abs_rows, dtype=np.uint8)

    def encode_view(self, view, mjai_log=None) -> V7Encoded:
        base = encode_public(view)
        if mjai_log is not None:
            abs_events = self.encode_abs_events(mjai_log)
        else:
            abs_events = encode_public_events_abs(view.public_events)
        rel_events, event_mask = relativize_events(abs_events, view.player_id, MAX_EVENTS)
        extra_spatial = defense_spatial_channels(view, abs_events)
        tiles = np.concatenate((base.tiles, extra_spatial), axis=-1).astype(np.float32, copy=False)
        return V7Encoded(
            tiles=tiles,
            global_state=base.global_state.astype(np.float32, copy=False),
            events=rel_events,
            event_mask=event_mask,
            actions=base.actions.astype(np.float32, copy=False),
            indices=base.indices,
            abs_events=abs_events,
            player_id=int(view.player_id),
        )


def _sdpa_self_attn(x: torch.Tensor, attn_mod: nn.MultiheadAttention, num_heads: int,
                    attn_keep_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-sync ``F.scaled_dot_product_attention`` using ``nn.MultiheadAttention`` weights."""
    B, L, W = x.shape
    head_dim = W // num_heads
    qkv = F.linear(x, attn_mod.in_proj_weight, attn_mod.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(B, L, num_heads, head_dim).transpose(1, 2)
    k = k.view(B, L, num_heads, head_dim).transpose(1, 2)
    v = v.view(B, L, num_heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_keep_mask, dropout_p=0.0)
    out = out.transpose(1, 2).contiguous().view(B, L, W)
    return F.linear(out, attn_mod.out_proj.weight, attn_mod.out_proj.bias)


def _sdpa_cross_attn(q_in: torch.Tensor, kv_in: torch.Tensor, attn_mod: nn.MultiheadAttention,
                     num_heads: int, kv_keep_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-sync cross-attention using ``nn.MultiheadAttention`` weights."""
    B, Lq, W = q_in.shape
    Lk = kv_in.size(1)
    head_dim = W // num_heads
    w_q, w_k, w_v = attn_mod.in_proj_weight.chunk(3, dim=0)
    if attn_mod.in_proj_bias is not None:
        b_q, b_k, b_v = attn_mod.in_proj_bias.chunk(3, dim=0)
    else:
        b_q = b_k = b_v = None
    q = F.linear(q_in, w_q, b_q).view(B, Lq, num_heads, head_dim).transpose(1, 2)
    k = F.linear(kv_in, w_k, b_k).view(B, Lk, num_heads, head_dim).transpose(1, 2)
    v = F.linear(kv_in, w_v, b_v).view(B, Lk, num_heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=kv_keep_mask, dropout_p=0.0)
    out = out.transpose(1, 2).contiguous().view(B, Lq, W)
    return F.linear(out, attn_mod.out_proj.weight, attn_mod.out_proj.bias)


class V8FastDualStreamRunner:
    """Zero-sync, SDPA + CUDA-Graphed inference runner wrapping ``V7DualStreamModel``.

    Shares weights directly with the underlying ``V7DualStreamModel`` instance.
    Supports:
      - ``precision`` in ``('fp16', 'bf16', 'fp32')`` (defaults to ``'fp16'`` on CUDA,
        ``'fp32'`` on CPU; LayerNorm and post-head calibration remain FP32).
      - ``use_cuda_graph``: static-shape graph capture for ``B=1`` System-1 inference
        (with packed 1-shot D2H output transfer) and bucketed ``B`` value-only leaf
        inference.
    """
    def __init__(
        self,
        model: V7DualStreamModel,
        calibration: dict,
        device: torch.device,
        *,
        precision: str | None = None,
        use_cuda_graph: bool = True,
        action_cap: int = DEFAULT_ACTION_CAP,
        leaf_buckets: tuple[int, ...] = DEFAULT_LEAF_BUCKETS,
        packed_system1_io: bool = False,
    ):
        self.model = model.eval()
        self.calibration = calibration
        self.device = torch.device(device)
        self.is_cuda = (self.device.type == 'cuda')
        if precision is None:
            precision = 'fp16' if self.is_cuda else 'fp32'
        if precision not in ('fp16', 'bf16', 'fp32'):
            raise ValueError(f'Unsupported precision: {precision}')
        self.precision = precision if self.is_cuda else 'fp32'
        self.amp_dtype = (
            torch.float16 if self.precision == 'fp16'
            else (torch.bfloat16 if self.precision == 'bf16' else None)
        )
        self.action_cap = int(action_cap)
        self.leaf_buckets = tuple(sorted(int(b) for b in leaf_buckets))

        # Precompute static causal lower-triangular keep mask (1, 1, L, L) and first-col mask
        causal_keep = torch.ones((MAX_EVENTS, MAX_EVENTS), dtype=torch.bool, device=self.device).tril(0)
        self._causal_keep = causal_keep.view(1, 1, MAX_EVENTS, MAX_EVENTS)
        first_col = torch.zeros((1, MAX_EVENTS), dtype=torch.bool, device=self.device)
        first_col[0, 0] = True
        self._first_col = first_col

        self.use_cuda_graph = bool(use_cuda_graph and self.is_cuda)
        self._b1_graph = None
        self.packed_system1_io = bool(packed_system1_io)
        self.b1_graph_status = 'disabled'
        self.b1_graph_error: str | None = None
        self.b1_graph_hits = 0
        self.b1_eager_calls = 0
        self.b1_action_cap_misses = 0
        self._leaf_graphs: dict[int, tuple] = {}
        if self.use_cuda_graph:
            try:
                self._init_b1_graph()
                self.b1_graph_status = 'captured'
            except RuntimeError as exc:
                message = str(exc).lower()
                fatal = any(bit in message for bit in ('out of memory', 'illegal memory access', 'device-side assert'))
                if fatal or not any(bit in message for bit in ('capture', 'cuda graph', 'cudagraph')):
                    raise
                self._b1_graph = None
                self.b1_graph_status = 'eager_after_capture_error'
                self.b1_graph_error = str(exc)

    def _autocast_ctx(self):
        if self.amp_dtype is not None:
            return torch.autocast('cuda', dtype=self.amp_dtype)
        return torch.autocast('cuda', enabled=False) if self.is_cuda else _NullCtx()

    def _encode_backbone(
        self,
        tiles: torch.Tensor,
        global_state: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        present: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync dual-stream backbone returning ``(board_context, h_tile, opp_seats)``."""
        m = self.model
        H = m.num_heads
        B, L, _ = events.shape

        lengths = event_mask.long().sum(dim=1).clamp(min=1)
        pos = m.ev_positions[:L].unsqueeze(0).expand(B, L)
        recency = (lengths.unsqueeze(1) - 1 - pos).clamp(0, MAX_EVENTS - 1)

        x = (
            m.ev_kind_emb(events[:, :, 0])
            + m.ev_actor_emb(events[:, :, 1])
            + m.ev_tile_emb(events[:, :, 2])
            + m.ev_red_emb(events[:, :, 3])
            + m.ev_tsumogiri_emb(events[:, :, 4])
            + m.ev_target_emb(events[:, :, 5])
            + m.ev_turn_emb(events[:, :, 6])
            + m.ev_pos_emb(pos)
            + m.ev_recency_emb(recency)
        )
        x = m.ev_in_norm(x)

        # Branch-free empty-stream guard (zero GPU->CPU sync)
        has_any = event_mask.any(dim=1, keepdim=True)
        safe_valid = torch.where(has_any, event_mask, self._first_col[:, :L].expand(B, L))
        ev_self_keep = self._causal_keep[:, :, :L, :L] & safe_valid[:, None, None, :]
        ev_cross_keep = safe_valid[:, None, None, :]

        for blk in m.event_blocks:
            h = blk.norm1(x)
            x = x + _sdpa_self_attn(h, blk.attn, H, attn_keep_mask=ev_self_keep)
            x = x + blk.ffn(blk.norm2(x))
        h_ev = m.event_out_norm(x)

        g = m.global_features(global_state) + m.availability_features(present.to(tiles.dtype))
        h_tile = (
            m.tile_features(tiles)
            + m.pattern_features(local_patterns(tiles[:, :, :20]))
            + m.tile_id(m.tile_ids).unsqueeze(0)
            + g.unsqueeze(1)
        )
        for idx, blk in enumerate(m.spatial_blocks):
            ht = blk.norm1(h_tile)
            h_tile = h_tile + _sdpa_self_attn(ht, blk.attn, H, attn_keep_mask=None)
            h_tile = h_tile + blk.ffn(blk.norm2(h_tile))
            if idx in m.cross_indices:
                cblk = m.tile_event_cross[str(idx)]
                qn = cblk.norm_q(h_tile)
                kvn = cblk.norm_kv(h_ev)
                h_tile = h_tile + _sdpa_cross_attn(qn, kvn, cblk.attn, H, kv_keep_mask=ev_cross_keep)
                h_tile = h_tile + cblk.ffn(cblk.norm2(h_tile))
        h_tile = m.spatial_out_norm(h_tile)

        q_seat = m.seat_queries.expand(B, -1, -1) + g.unsqueeze(1)
        ce = m.seat_event_cross
        q_seat = q_seat + _sdpa_cross_attn(ce.norm_q(q_seat), ce.norm_kv(h_ev), ce.attn, H, kv_keep_mask=ev_cross_keep)
        q_seat = q_seat + ce.ffn(ce.norm2(q_seat))

        ct = m.seat_tile_cross
        q_seat = q_seat + _sdpa_cross_attn(ct.norm_q(q_seat), ct.norm_kv(h_tile), ct.attn, H, kv_keep_mask=None)
        q_seat = q_seat + ct.ffn(ct.norm2(q_seat))

        q_seat = m.seat_out_norm(q_seat)
        self_seat = q_seat[:, 0]
        opp_seats = q_seat[:, 1:]
        opp_pool = opp_seats.mean(dim=1)
        board_context = torch.cat((h_tile.mean(dim=1), g, self_seat, opp_pool), dim=-1)
        return board_context, h_tile, opp_seats

    def forward_full_packed(
        self,
        tiles: torch.Tensor,
        global_state: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        actions_v2: torch.Tensor,
        action_mask: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync full System-1 forward returning a flat ``(B, A + 264)`` float32 tensor:
          [0 : A]           policy_logits (masked with -inf)
          [A : A+3]         calibrated tenpai_prob (3,)
          [A+3 : A+105]     calibrated wait_prob (3*34,)
          [A+105 : A+123]   calibrated ron_bucket_prob (3*6,)
          [A+123 : A+259]   calibrated owner_prob (34*4,)
          [A+259 : A+263]   calibrated rank_prob (4,)
          [A+263 : A+264]   delta_pred (1,)
        """
        m = self.model
        A = actions_v2.size(1)
        with self._autocast_ctx():
            actions_clean = actions_v2.masked_fill(~action_mask[:, :, None], 0.0)
            board_context, h_tile, opp_seats = self._encode_backbone(
                tiles, global_state, events, event_mask, present
            )
            opp_pool = opp_seats.mean(dim=1)

            target_emb = actions_clean[:, :, 12:46] @ h_tile
            consumed_emb = actions_clean[:, :, 47:81] @ h_tile
            act_emb = m.action_features(actions_clean)
            actor_in = torch.cat((
                board_context.unsqueeze(1).expand(-1, A, -1),
                target_emb + consumed_emb,
                act_emb,
            ), dim=-1)
            base_logits = m.actor(actor_in).squeeze(-1).float()
            riichi_logit = m.riichi_head(board_context).squeeze(-1).float()

            opportunity = (present[:, 0] > 0.5) & (present[:, 5] > 0.5)
            sign = (actions_clean[:, :, 5] - actions_clean[:, :, 0]).float().masked_fill(~action_mask, 0.0)
            merged = base_logits + opportunity[:, None].float() * sign * (riichi_logit[:, None] * 0.5)
            policy_logits = merged.masked_fill(~action_mask, -torch.inf)

            tenpai_logits = m.tenpai_head(opp_seats).squeeze(-1).float()
            ron_bucket_logits = m.ron_bucket_head(opp_seats).float()

            opp_p = m.wait_opp_proj(opp_seats).unsqueeze(2).expand(-1, -1, 34, -1)
            tile_p = m.wait_tile_proj(h_tile).unsqueeze(1).expand(-1, 3, -1, -1)
            wait_pair = torch.cat((opp_p * tile_p, opp_p + tile_p), dim=-1)
            wait_logits = m.wait_head(wait_pair).squeeze(-1).float()

            owner_in = torch.cat((h_tile, opp_pool.unsqueeze(1).expand(-1, 34, -1)), dim=-1)
            owner_logits = m.owner_head(owner_in).float()

            rank_logits = m.rank_value_head(board_context).float()
            delta_pred = m.delta_value_head(board_context)  # (B, 1)

        cal = self.calibration
        tp_prob = torch.sigmoid(tenpai_logits / float(cal['T_tenpai']) + float(cal['b_tenpai']))
        wt_prob = torch.sigmoid(wait_logits / float(cal['T_wait']) + float(cal['b_wait'])).reshape(-1, 102)
        bk_prob = torch.softmax(ron_bucket_logits / float(cal['T_ron_bucket']), dim=-1).reshape(-1, 18)
        ow_prob = torch.softmax(owner_logits / float(cal['T_owner']), dim=-1).reshape(-1, 136)
        rk_prob = torch.softmax(rank_logits / float(cal['T_rank']), dim=-1)
        return torch.cat((policy_logits, tp_prob, wt_prob, bk_prob, ow_prob, rk_prob, delta_pred.float()), dim=-1)

    def forward_value_only(
        self,
        tiles: torch.Tensor,
        global_state: torch.Tensor,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        present: torch.Tensor,
        *,
        need_rank_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fast value-only leaf evaluation skipping policy, wait(3x34), owner, and ron_bucket heads."""
        m = self.model
        with self._autocast_ctx():
            board_context, _, _ = self._encode_backbone(tiles, global_state, events, event_mask, present)
            delta_pred = m.delta_value_head(board_context).squeeze(-1).float()
            rank_logits = m.rank_value_head(board_context).float() if need_rank_logits else None
        return delta_pred, rank_logits

    @torch.inference_mode()
    def _init_b1_graph(self):
        A = self.action_cap
        layout = (
            ('tiles', (1, 34, TILE_CHANNELS), torch.float32),
            ('gstate', (1, GLOBAL_SIZE), torch.float32),
            ('events', (1, MAX_EVENTS, EVENT_DIM), torch.long),
            ('ev_mask', (1, MAX_EVENTS), torch.bool),
            ('acts', (1, A, 86), torch.float32),
            ('act_mask', (1, A), torch.bool),
            ('present', (1, 12), torch.float32),
        )
        if self.packed_system1_io:
            fields = []
            total = 0
            for name, shape, dtype in layout:
                align = torch.empty((), dtype=dtype).element_size()
                total = ((total + align - 1) // align) * align
                size = int(np.prod(shape)) * align
                fields.append((name, shape, dtype, total, size))
                total += size
            self._h_b1_slab = torch.zeros(total, dtype=torch.uint8, pin_memory=True)
            self._s_b1_slab = torch.zeros(total, dtype=torch.uint8, device=self.device)
            self._h_b1_numpy = {}
            for name, shape, dtype, offset, size in fields:
                h = self._h_b1_slab[offset:offset + size].view(dtype).reshape(shape)
                d = self._s_b1_slab[offset:offset + size].view(dtype).reshape(shape)
                setattr(self, '_h_' + name, h)
                setattr(self, '_s_' + name, d)
                self._h_b1_numpy[name] = h.numpy()
        else:
            for name, shape, dtype in layout:
                setattr(self, '_h_' + name, torch.zeros(shape, dtype=dtype, pin_memory=True))
                setattr(self, '_s_' + name, torch.zeros(shape, dtype=dtype, device=self.device))
        self._s_ev_mask[0, 0] = True
        self._s_acts[0, 0, 0] = 1.0
        self._s_act_mask[0, 0] = True
        self._s_present[0, 0] = 1.0

        self._h_out = torch.zeros((1, A + 264), dtype=torch.float32, pin_memory=True)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self.forward_full_packed(
                    self._s_tiles, self._s_gstate, self._s_events, self._s_ev_mask,
                    self._s_acts, self._s_act_mask, self._s_present,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._s_out = self.forward_full_packed(
                self._s_tiles, self._s_gstate, self._s_events, self._s_ev_mask,
                self._s_acts, self._s_act_mask, self._s_present,
            )
        self._b1_graph = g

    @torch.inference_mode()
    def _get_or_create_leaf_graph(self, bucket: int):
        entry = self._leaf_graphs.get(bucket)
        if entry is not None:
            return entry
        s_tiles = torch.zeros((bucket, 34, TILE_CHANNELS), dtype=torch.float32, device=self.device)
        s_gstate = torch.zeros((bucket, GLOBAL_SIZE), dtype=torch.float32, device=self.device)
        s_events = torch.zeros((bucket, MAX_EVENTS, EVENT_DIM), dtype=torch.long, device=self.device)
        s_ev_mask = torch.zeros((bucket, MAX_EVENTS), dtype=torch.bool, device=self.device)
        s_ev_mask[:, 0] = True
        s_present = torch.zeros((bucket, 12), dtype=torch.float32, device=self.device)
        s_present[:, 0] = 1.0

        h_out = torch.zeros((bucket, 5), dtype=torch.float32, pin_memory=True)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                dp, rl = self.forward_value_only(
                    s_tiles, s_gstate, s_events, s_ev_mask, s_present, need_rank_logits=True
                )
                _ = torch.cat((dp.unsqueeze(-1), rl), dim=-1)
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            dp, rl = self.forward_value_only(
                s_tiles, s_gstate, s_events, s_ev_mask, s_present, need_rank_logits=True
            )
            s_out = torch.cat((dp.unsqueeze(-1), rl), dim=-1)
        entry = (g, s_tiles, s_gstate, s_events, s_ev_mask, s_present, s_out, h_out)
        self._leaf_graphs[bucket] = entry
        return entry

    @torch.inference_mode()
    def infer_system1(self, enc: V7Encoded) -> V7DecisionInfo:
        acts_v2_np, present_np = derive_actions_cpu_v2(enc.actions)
        n_act = len(acts_v2_np)

        if self._b1_graph is not None and n_act <= self.action_cap:
            A = self.action_cap
            self.b1_graph_hits += 1
            if self.packed_system1_io:
                h = self._h_b1_numpy
                h['tiles'][0] = enc.tiles
                h['gstate'][0] = enc.global_state
                h['events'][0] = enc.events
                h['ev_mask'][0] = enc.event_mask
                h['acts'][0, :n_act] = acts_v2_np
                h['acts'][0, n_act:] = 0.
                h['act_mask'][0, :n_act] = True
                h['act_mask'][0, n_act:] = False
                h['present'][0] = present_np
                self._s_b1_slab.copy_(self._h_b1_slab, non_blocking=True)
            else:
                self._h_tiles[0].copy_(torch.from_numpy(enc.tiles))
                self._h_gstate[0].copy_(torch.from_numpy(enc.global_state))
                self._h_events[0].copy_(torch.from_numpy(enc.events.astype(np.int64, copy=False)))
                self._h_ev_mask[0].copy_(torch.from_numpy(enc.event_mask))
                self._h_acts.zero_()
                self._h_acts[0, :n_act].copy_(torch.from_numpy(acts_v2_np))
                self._h_act_mask.zero_()
                self._h_act_mask[0, :n_act] = True
                self._h_present[0].copy_(torch.from_numpy(present_np))

                self._s_tiles.copy_(self._h_tiles, non_blocking=True)
                self._s_gstate.copy_(self._h_gstate, non_blocking=True)
                self._s_events.copy_(self._h_events, non_blocking=True)
                self._s_ev_mask.copy_(self._h_ev_mask, non_blocking=True)
                self._s_acts.copy_(self._h_acts, non_blocking=True)
                self._s_act_mask.copy_(self._h_act_mask, non_blocking=True)
                self._s_present.copy_(self._h_present, non_blocking=True)

            self._b1_graph.replay()
            self._h_out.copy_(self._s_out, non_blocking=False)
            vec = self._h_out[0].numpy()
            logits_np = vec[:n_act]
            off = A
        else:
            self.b1_eager_calls += 1
            self.b1_action_cap_misses += int(self._b1_graph is not None and n_act > self.action_cap)
            tiles = torch.from_numpy(enc.tiles).unsqueeze(0).to(self.device)
            gstate = torch.from_numpy(enc.global_state).unsqueeze(0).to(self.device)
            events = torch.from_numpy(enc.events.astype(np.int64, copy=False)).unsqueeze(0).to(self.device)
            ev_mask = torch.from_numpy(enc.event_mask).unsqueeze(0).to(self.device)
            acts = torch.from_numpy(acts_v2_np).unsqueeze(0).to(self.device)
            act_mask = torch.ones((1, n_act), dtype=torch.bool, device=self.device)
            present = torch.from_numpy(present_np).unsqueeze(0).to(self.device)
            packed = self.forward_full_packed(tiles, gstate, events, ev_mask, acts, act_mask, present)
            vec = packed[0].cpu().numpy()
            logits_np = vec[:n_act]
            off = n_act

        # Numerically stable CPU softmax + top-2 margin on tiny vector (n_act <= ~20)
        best_slot = int(np.argmax(logits_np))
        max_l = float(logits_np[best_slot])
        exp_l = np.exp(logits_np - max_l)
        probs = (exp_l / float(exp_l.sum())).astype(np.float32)
        if n_act >= 2:
            part = np.partition(logits_np, -2)
            margin = float(part[-1] - part[-2])
        else:
            margin = float('inf')

        tp_prob = vec[off:off + 3].copy()
        wt_prob = vec[off + 3:off + 105].reshape(3, 34).copy()
        bk_prob = vec[off + 105:off + 123].reshape(3, 6).copy()
        ow_prob = vec[off + 123:off + 259].reshape(34, 4).copy()
        rk_prob = vec[off + 259:off + 263].copy()
        delta_pred = float(vec[off + 263])

        return V7DecisionInfo(
            chosen_index=enc.indices[best_slot],
            indices=enc.indices,
            margin=margin,
            policy_probs=probs,
            tenpai_prob=tp_prob,
            wait_prob=wt_prob,
            ron_bucket_prob=bk_prob,
            owner_prob=ow_prob,
            rank_prob=rk_prob,
            delta_pred=delta_pred,
        )

    @torch.inference_mode()
    def infer_leaf_values(
        self,
        tiles_np: np.ndarray,
        gstate_np: np.ndarray,
        events_np: np.ndarray,
        ev_mask_np: np.ndarray,
        present_np: np.ndarray,
        *,
        need_rank_logits: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Batched value-only evaluation for ``B`` search leaves."""
        B = len(tiles_np)
        if B == 0:
            return np.zeros((0,), dtype=np.float32), (np.zeros((0, 4), dtype=np.float32) if need_rank_logits else None)

        bucket = None
        if self.use_cuda_graph:
            for b in self.leaf_buckets:
                if B <= b:
                    bucket = b
                    break

        if bucket is not None:
            g, s_tiles, s_gstate, s_events, s_ev_mask, s_present, s_out, h_out = self._get_or_create_leaf_graph(bucket)
            s_tiles[:B].copy_(torch.from_numpy(tiles_np), non_blocking=True)
            s_gstate[:B].copy_(torch.from_numpy(gstate_np), non_blocking=True)
            s_events[:B].copy_(torch.from_numpy(events_np.astype(np.int64, copy=False)), non_blocking=True)
            s_ev_mask[:B].copy_(torch.from_numpy(ev_mask_np), non_blocking=True)
            s_present[:B].copy_(torch.from_numpy(present_np), non_blocking=True)
            if B < bucket:
                s_ev_mask[B:].zero_()
                s_ev_mask[B:, 0] = True
            g.replay()
            h_out[:B].copy_(s_out[:B], non_blocking=False)
            arr = h_out[:B].numpy()
            delta = arr[:, 0].copy()
            rk = arr[:, 1:5].copy() if need_rank_logits else None
            return delta, rk

        tiles = torch.from_numpy(tiles_np).to(self.device)
        gstate = torch.from_numpy(gstate_np).to(self.device)
        events = torch.from_numpy(events_np.astype(np.int64, copy=False)).to(self.device)
        ev_mask = torch.from_numpy(ev_mask_np).to(self.device)
        present = torch.from_numpy(present_np).to(self.device)
        dp, rl = self.forward_value_only(
            tiles, gstate, events, ev_mask, present, need_rank_logits=need_rank_logits
        )
        return dp.cpu().numpy(), (rl.cpu().numpy() if rl is not None else None)


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class V8FastSystem1Agent:
    """Drop-in ultra-low-latency replacement for ``V7System1Agent`` (< 3 ms on RTX 4060).

    Strictly zero-leakage: accepts only ``DecisionView`` and optional ``mjai_log``.
    """
    def __init__(
        self,
        checkpoint,
        device=None,
        *,
        use_calibration: bool = True,
        precision: str | None = None,
        use_cuda_graph: bool = True,
        use_incremental_cache: bool = True,
        packed_system1_io: bool = False,
    ):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.model, self.meta = load_v7_checkpoint(checkpoint, map_location=self.device)
        self.model.eval()
        self.calibration = resolve_calibration(checkpoint, self.meta, use_calibration=use_calibration)
        self.runner = V8FastDualStreamRunner(
            self.model,
            self.calibration,
            self.device,
            precision=precision,
            use_cuda_graph=use_cuda_graph,
            packed_system1_io=packed_system1_io,
        )
        self.use_incremental_cache = bool(use_incremental_cache)
        self.event_cache = IncrementalPublicEventCache()
        self.last_encoded: V7Encoded | None = None

    def reset_cache(self):
        self.event_cache.reset()
        self.last_encoded = None

    def encode_view(self, view, mjai_log=None) -> V7Encoded:
        if self.use_incremental_cache:
            enc = self.event_cache.encode_view(view, mjai_log=mjai_log)
        else:
            full_pub = public_history(mjai_log) if mjai_log is not None else None
            from v7_features import encode_v7
            enc = encode_v7(view, full_public_events=full_pub)
        self.last_encoded = enc
        return enc

    @torch.inference_mode()
    def evaluate_view(self, view, mjai_log=None) -> V7DecisionInfo:
        enc = self.encode_view(view, mjai_log=mjai_log)
        return self.runner.infer_system1(enc)

    def choose(self, view, mjai_log=None) -> int:
        return self.evaluate_view(view, mjai_log=mjai_log).chosen_index
