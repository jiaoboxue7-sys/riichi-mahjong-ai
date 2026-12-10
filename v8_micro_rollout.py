"""v8 Distilled Micro-Rollout Network (~0.51M params) & Lockstep Batched Hybrid Rollout.

Solves the rollout policy mismatch of heuristic ``_fast_rollout_action`` without sacrificing
search latency:
  1. ``V8MicroRolloutNet`` (~0.51M parameters, 20x smaller than the 10.28M System-1 model):
     3-layer zero-sync SDPA spatial Transformer over the 34 tile tokens (21 instantaneous
     public/own spatial channels + 46 global features + 86-d legal candidate descriptors),
     omitting the 96-token causal event stream for ultra-fast batched GPU execution.
  2. ``V8MicroRolloutRunner``: bucketed FP16 ``torch.cuda.CUDAGraph`` inference engine
     processing ``B in {16, 32, 64, 96, 128}`` active particle decision seats in < 0.6 ms.
  3. ``LockstepHybridRolloutController``: advances all ``M_active x Delta_K`` particle
     environments ply-by-ply in lockstep:
       - First ``k_neural_plies`` (default 4) plies: batched GPU ``V8MicroRolloutNet``
         (with optional temperature / IS-PUCT prior guidance) for all multi-option tactical
         decisions across self and opponents;
       - Remaining plies up to ``rollout_plies`` (default 12): seamless ``fast_rollout_action_v8``
         continuation to leaf evaluation.
  4. Strict Zero-Leakage: each particle seat observes ONLY its own sampled/concealed hand
     inside the shadow particle ``Observation`` plus public board state.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from env_adapter import RED_TILES
from full_policy import local_patterns
from riichienv import Phase
from v7_mibs import _scores_to_rank_utility, _tile_sig
from v8_fast_search import fast_rollout_action_v8, match_candidate_in_legal_v8

V8_MICRO_ROLLOUT_FORMAT = 'v8-micro-rollout-v1'
MICRO_TILE_CHANNELS = 21
MICRO_GLOBAL_SIZE = 46
MICRO_ACTION_CAP = 20
MICRO_BATCH_BUCKETS = (16, 32, 64, 96, 128)


class _FastSpatialBlock(nn.Module):
    def __init__(self, width: int, num_heads: int, ffn_mult: int = 2, dropout: float = 0.05):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * ffn_mult, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, W = x.shape
        H = self.num_heads
        D = W // H
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, L, H, D).transpose(1, 2)
        k = k.view(B, L, H, D).transpose(1, 2)
        v = v.view(B, L, H, D).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, L, W))
        x = x + self.ffn(self.norm2(x))
        return x


class V8MicroRolloutNet(nn.Module):
    """~0.49M-parameter distilled rollout policy network."""
    def __init__(self, width: int = 128, num_layers: int = 2, num_heads: int = 4,
                 ffn_mult: int = 2, dropout: float = 0.05):
        super().__init__()
        self.width = int(width)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.ffn_mult = int(ffn_mult)
        self.dropout = float(dropout)

        self.global_features = nn.Sequential(
            nn.Linear(MICRO_GLOBAL_SIZE, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.availability_features = nn.Linear(12, width)
        self.tile_features = nn.Linear(MICRO_TILE_CHANNELS, width)
        self.pattern_features = nn.Linear(9, width)
        self.tile_id = nn.Embedding(34, width)
        self.register_buffer('tile_ids', torch.arange(34), persistent=False)

        self.blocks = nn.ModuleList([
            _FastSpatialBlock(width, num_heads, ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(width)

        self.action_features = nn.Linear(86, width)
        self.ctx_actor_proj = nn.Linear(3 * width, width)
        self.tc_actor_proj = nn.Linear(width, width, bias=False)
        self.actor = nn.Sequential(
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        self.riichi_head = nn.Sequential(
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        # Training-only auxiliary value head (improves board representation during distillation)
        self.delta_aux_head = nn.Sequential(
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def forward(
        self,
        tiles: torch.Tensor,
        global_state: torch.Tensor,
        actions_v2: torch.Tensor,
        action_mask: torch.Tensor,
        present: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
    ):
        tiles_21 = tiles[:, :, :MICRO_TILE_CHANNELS]
        if present is None:
            present = ((actions_v2[:, :, :12] == 1.0) & action_mask[:, :, None]).any(dim=1).to(tiles_21.dtype)
        else:
            present = present.to(tiles_21.dtype)

        actions_clean = actions_v2.masked_fill(~action_mask[:, :, None], 0.0)
        g = self.global_features(global_state) + self.availability_features(present)
        h = (
            self.tile_features(tiles_21)
            + self.pattern_features(local_patterns(tiles_21[:, :, :20]))
            + self.tile_id(self.tile_ids).unsqueeze(0)
            + g.unsqueeze(1)
        )
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        ctx = torch.cat((h.mean(dim=1), h.amax(dim=1), g), dim=-1)  # (B, 3*W)
        target_emb = actions_clean[:, :, 12:46] @ h
        consumed_emb = actions_clean[:, :, 47:81] @ h
        actor_hidden = (
            self.ctx_actor_proj(ctx).unsqueeze(1)
            + self.tc_actor_proj(target_emb + consumed_emb)
            + self.action_features(actions_clean)
        )
        base_logits = self.actor(actor_hidden).squeeze(-1).float()
        riichi_logit = self.riichi_head(ctx).squeeze(-1).float()

        opportunity = (present[:, 0] > 0.5) & (present[:, 5] > 0.5)
        sign = (actions_clean[:, :, 5] - actions_clean[:, :, 0]).float().masked_fill(~action_mask, 0.0)
        merged = base_logits + opportunity[:, None].float() * sign * (riichi_logit[:, None] * 0.5)
        policy_logits = merged.masked_fill(~action_mask, -torch.inf)

        if return_aux:
            delta_pred = self.delta_aux_head(ctx).squeeze(-1).float()
            return {'policy_logits': policy_logits, 'delta_pred': delta_pred}
        return policy_logits


def save_micro_rollout_checkpoint(model: V8MicroRolloutNet, path, **metadata):
    torch.save({
        'format': V8_MICRO_ROLLOUT_FORMAT,
        'config': {
            'width': model.width,
            'num_layers': model.num_layers,
            'num_heads': model.num_heads,
            'ffn_mult': model.ffn_mult,
            'dropout': model.dropout,
        },
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        **metadata,
    }, Path(path))


def load_micro_rollout_checkpoint(path, map_location='cpu') -> tuple[V8MicroRolloutNet, dict]:
    saved = torch.load(path, map_location=map_location, weights_only=True)
    if saved.get('format') != V8_MICRO_ROLLOUT_FORMAT:
        raise ValueError(f'Unexpected micro-rollout checkpoint format: {saved.get("format")}')
    model = V8MicroRolloutNet(**saved['config'])
    model.load_state_dict(saved['state_dict'], strict=True)
    return model.to(map_location).eval(), {k: v for k, v in saved.items() if k != 'state_dict'}


def encode_obs_for_micro_rollout(
    obs,
    tiles_out: np.ndarray,
    gstate_out: np.ndarray,
    actions_out: np.ndarray,
    act_mask_out: np.ndarray,
    present_out: np.ndarray,
    *,
    suppress_ron: bool = False,
    action_cap: int = MICRO_ACTION_CAP,
) -> list:
    """Zero-``player_view`` C-attribute observation encoder for ``V8MicroRolloutNet``.

    Fills pre-zeroed slice views for one seat and returns the list of deduplicated
    ``riichienv.Action`` objects aligned with ``actions_out[:len(rep_actions)]``.
    """
    pid = int(obs.player_id)
    hand = list(obs.hand)
    drawn = obs.drawn_tile
    drawn_in_hand = drawn if (drawn is not None and drawn in hand) else None
    doras = obs.dora_indicators
    discards = obs.discards
    melds_raw = obs.melds
    scores = obs.scores
    riichi_decl = obs.riichi_declared
    oya = int(obs.oya)
    round_wind = int(obs.round_wind)
    honba = int(obs.honba)
    riichi_sticks = int(obs.riichi_sticks)
    kyoku_number = int(obs.kyoku_index) + 1

    vis_counts = [0] * 34
    seen_phys = set()
    for t in hand:
        tt = t >> 2
        tiles_out[tt, 0] += 0.25
        if t == 16 or t == 52 or t == 88:
            tiles_out[tt, 1] += 1.0
        if t not in seen_phys:
            seen_phys.add(t)
            vis_counts[tt] += 1
    if drawn_in_hand is not None:
        tiles_out[drawn_in_hand >> 2, 2] = 1.0
    for t in doras:
        tt = t >> 2
        tiles_out[tt, 3] += 0.25
        if t not in seen_phys:
            seen_phys.add(t)
            vis_counts[tt] += 1

    opened_cnt = [0, 0, 0, 0]
    closed_quads = [0, 0, 0, 0]
    quads = 0
    max_river_len = 0
    total_river_len = 0

    for rel in range(4):
        seat = (pid + rel) & 3
        river = discards[seat]
        rlen = len(river)
        total_river_len += rlen
        if rlen > max_river_len:
            max_river_len = rlen
        if rlen > 0:
            inv_rlen = 1.0 / rlen
            for pos, t in enumerate(river):
                tt = t >> 2
                tiles_out[tt, 4 + rel] += 0.25
                tiles_out[tt, 16 + rel] = (pos + 1) * inv_rlen
                if t not in seen_phys:
                    seen_phys.add(t)
                    vis_counts[tt] += 1
            tiles_out[river[-1] >> 2, 12 + rel] = 1.0

        ms = melds_raw[seat]
        op_s = 0
        cq_s = 0
        for m in ms:
            is_open = bool(m.opened)
            if is_open:
                op_s += 1
            else:
                cq_s += 1
            mtiles = m.tiles
            if len(mtiles) == 4:
                quads += 1
            for t in mtiles:
                tt = t >> 2
                tiles_out[tt, 8 + rel] += 0.25
                if t not in seen_phys:
                    seen_phys.add(t)
                    vis_counts[tt] += 1
        opened_cnt[seat] = op_s
        closed_quads[seat] = cq_s

        gstate_out[rel] = scores[seat] / 50000.0
        gstate_out[4 + rel] = 1.0 if riichi_decl[seat] else 0.0
        gstate_out[8 + rel] = 1.0 if seat == oya else 0.0
        gstate_out[25 + rel] = rlen / 24.0

    for tt in range(34):
        tiles_out[tt, 20] = vis_counts[tt] * 0.25

    gstate_out[12 + min(3, round_wind)] = 1.0
    gstate_out[16 + ((pid - oya) & 3)] = 1.0
    gstate_out[20] = honba / 10.0
    gstate_out[21] = riichi_sticks / 10.0
    gstate_out[22] = len(hand) / 14.0
    gstate_out[23] = len(melds_raw[pid]) / 4.0
    gstate_out[24] = max_river_len / 24.0
    gstate_out[29] = 1.0 if drawn_in_hand is not None else 0.0
    gstate_out[30] = total_river_len / 80.0
    gstate_out[31] = 1.0

    own_extra = len(hand) - (13 - 3 * len(melds_raw[pid]))
    draws = total_river_len + quads - sum(opened_cnt) + own_extra
    live = 70 - draws
    gstate_out[32 + (kyoku_number - 1)] = 1.0
    gstate_out[36] = live / 70.0
    gstate_out[37] = 1.0 if opened_cnt[pid] == 0 else 0.0
    for rel in range(4):
        seat = (pid + rel) & 3
        gstate_out[38 + rel] = opened_cnt[seat] * 0.25
        gstate_out[42 + rel] = closed_quads[seat] * 0.25

    # Deduplicate legal actions directly via integer signature tuples
    rep_actions = []
    seen_keys = set()
    for a in obs.legal_actions():
        k = int(a.action_type)
        if suppress_ron and k == 4:
            continue
        if k in (4, 6, 7, 10):
            key = (k,)
            tt = 34
            is_red = 0
            is_drawn = 0
            cons = ()
            red_cons = 0
        else:
            tl = a.tile
            has_tl = (tl is not None and 0 <= tl < 136)
            tt = (tl >> 2) if has_tl else 34
            is_red = int(has_tl and (tl == 16 or tl == 52 or tl == 88))
            is_drawn = int(has_tl and drawn_in_hand is not None and tl == drawn_in_hand)
            cons = tuple(a.consume_tiles)
            if not cons:
                red_cons = 0
                key = (k, tt, is_red, is_drawn)
            else:
                red_cons = sum(1 for c in cons if c == 16 or c == 52 or c == 88)
                key = (k, tt, is_red, is_drawn, tuple(sorted(c >> 2 for c in cons)), red_cons)

        if key in seen_keys:
            continue
        seen_keys.add(key)
        slot = len(rep_actions)
        if slot >= action_cap:
            break
        rep_actions.append(a)
        act_mask_out[slot] = True
        present_out[k] = 1.0
        actions_out[slot, k] = 1.0
        actions_out[slot, 12 + tt] = 1.0
        for c in cons:
            actions_out[slot, 47 + (c >> 2)] += 0.25
        actions_out[slot, 81] = float(is_red)
        actions_out[slot, 82] = float(is_drawn)
        if cons:
            actions_out[slot, 83] = red_cons / 3.0
            actions_out[slot, 84] = len(cons) * 0.25

    # Derived column 85 (decline riichi opportunity)
    if present_out[0] > 0.5 and present_out[5] > 0.5:
        n_rep = len(rep_actions)
        for s in range(n_rep):
            if actions_out[s, 0] == 1.0:
                actions_out[s, 85] = 1.0

    return rep_actions


class V8MicroRolloutRunner:
    """Bucketed FP16 CUDA-Graph inference runner for ``V8MicroRolloutNet``."""
    def __init__(
        self,
        model: V8MicroRolloutNet,
        device=None,
        *,
        precision: str | None = None,
        use_cuda_graph: bool = True,
        action_cap: int = MICRO_ACTION_CAP,
        buckets: tuple[int, ...] = MICRO_BATCH_BUCKETS,
    ):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.is_cuda = (self.device.type == 'cuda')
        if precision is None:
            precision = 'fp16' if self.is_cuda else 'fp32'
        self.precision = precision if self.is_cuda else 'fp32'
        # Clone a dedicated native-dtype inference module (avoids per-op autocast cast kernels!)
        import copy
        self.model = copy.deepcopy(model).to(self.device).eval()
        if self.precision == 'fp16':
            self.model = self.model.half()
            self._net_dtype = torch.float16
        elif self.precision == 'bf16':
            self.model = self.model.bfloat16()
            self._net_dtype = torch.bfloat16
        else:
            self._net_dtype = torch.float32
        self.amp_dtype = None
        self.action_cap = int(action_cap)
        self.buckets = tuple(sorted(int(b) for b in buckets))
        self.use_cuda_graph = bool(use_cuda_graph and self.is_cuda)
        self._row_floats = 34 * MICRO_TILE_CHANNELS + MICRO_GLOBAL_SIZE + self.action_cap * 86 + self.action_cap + 12
        max_b = max(self.buckets) if self.buckets else 128
        self._h_packed = (
            torch.zeros((max_b, self._row_floats), dtype=torch.float32, pin_memory=True)
            if self.use_cuda_graph else None
        )
        self._graphs: dict[int, tuple] = {}

    def get_pinned_encoder_views(self, batch_size: int):
        """Return zero-copy NumPy views into the pinned host staging buffer for ``batch_size`` rows."""
        A = self.action_cap
        if self._h_packed is not None and batch_size <= self._h_packed.size(0):
            buf = self._h_packed[:batch_size].numpy()
            buf.fill(0.0)
        else:
            buf = np.zeros((batch_size, self._row_floats), dtype=np.float32)
        o1 = 34 * MICRO_TILE_CHANNELS
        o2 = o1 + MICRO_GLOBAL_SIZE
        o3 = o2 + A * 86
        o4 = o3 + A
        tiles_v = buf[:, :o1].reshape(batch_size, 34, MICRO_TILE_CHANNELS)
        gstate_v = buf[:, o1:o2]
        acts_v = buf[:, o2:o3].reshape(batch_size, A, 86)
        mask_f_v = buf[:, o3:o4]
        pres_v = buf[:, o4:o4 + 12]
        return buf, tiles_v, gstate_v, acts_v, mask_f_v, pres_v

    def _forward_amp(self, tiles, gstate, acts, act_mask, present):
        dt = self._net_dtype
        if tiles.dtype != dt:
            tiles = tiles.to(dt)
            gstate = gstate.to(dt)
            acts = acts.to(dt)
            present = present.to(dt)
        return self.model(tiles, gstate, acts, act_mask, present, return_aux=False)

    @torch.inference_mode()
    def _get_graph(self, bucket: int):
        entry = self._graphs.get(bucket)
        if entry is not None:
            return entry
        A = self.action_cap
        o1 = 34 * MICRO_TILE_CHANNELS
        o2 = o1 + MICRO_GLOBAL_SIZE
        o3 = o2 + A * 86
        o4 = o3 + A

        s_packed = torch.zeros((bucket, self._row_floats), dtype=torch.float32, device=self.device)
        # Ensure non-empty valid candidate slot 0 during warmup/capture
        s_packed[:, o2] = 1.0
        s_packed[:, o3] = 1.0
        s_packed[:, o4] = 1.0
        h_logits = torch.zeros((bucket, A), dtype=torch.float32, pin_memory=True)

        def run_from_packed():
            s_tiles = s_packed[:, :o1].view(bucket, 34, MICRO_TILE_CHANNELS)
            s_gstate = s_packed[:, o1:o2]
            s_acts = s_packed[:, o2:o3].view(bucket, A, 86)
            s_mask = s_packed[:, o3:o4] > 0.5
            s_present = s_packed[:, o4:o4 + 12]
            return self._forward_amp(s_tiles, s_gstate, s_acts, s_mask, s_present)

        st = torch.cuda.Stream(device=self.device)
        st.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(st):
            for _ in range(3):
                _ = run_from_packed()
        torch.cuda.current_stream(self.device).wait_stream(st)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            s_logits = run_from_packed()
        entry = (g, s_packed, s_logits, h_logits)
        self._graphs[bucket] = entry
        return entry

    @torch.inference_mode()
    def infer_pinned(self, batch_size: int) -> np.ndarray:
        """Fastest path: inputs already written into ``get_pinned_encoder_views(batch_size)``."""
        B = int(batch_size)
        if B == 0:
            return np.zeros((0, self.action_cap), dtype=np.float32)
        A = self.action_cap
        o3 = 34 * MICRO_TILE_CHANNELS + MICRO_GLOBAL_SIZE + A * 86
        for b in self.buckets:
            if B <= b:
                g, s_packed, s_logits, h_logits = self._get_graph(b)
                if B < b:
                    self._h_packed[B:b].zero_()
                    self._h_packed[B:b, o3] = 1.0
                # Single async pinned DMA H2D copy for all 5 tensors combined!
                s_packed.copy_(self._h_packed[:b], non_blocking=True)
                g.replay()
                h_logits[:B].copy_(s_logits[:B], non_blocking=False)
                return h_logits[:B].numpy()
        # Fallback if B > max_bucket
        buf = self._h_packed[:B] if (self._h_packed is not None and B <= self._h_packed.size(0)) else None
        if buf is None:
            raise ValueError(f'Batch size {B} exceeds preallocated pinned buffer')
        o1 = 34 * MICRO_TILE_CHANNELS
        o2 = o1 + MICRO_GLOBAL_SIZE
        o4 = o3 + A
        gp = buf.to(self.device)
        return self._forward_amp(
            gp[:, :o1].view(B, 34, MICRO_TILE_CHANNELS),
            gp[:, o1:o2],
            gp[:, o2:o3].view(B, A, 86),
            gp[:, o3:o4] > 0.5,
            gp[:, o4:o4 + 12],
        ).cpu().numpy()

    @torch.inference_mode()
    def infer_batch_logits(
        self,
        tiles_np: np.ndarray,
        gstate_np: np.ndarray,
        acts_np: np.ndarray,
        mask_np: np.ndarray,
        present_np: np.ndarray,
    ) -> np.ndarray:
        B = len(tiles_np)
        if B == 0:
            return np.zeros((0, self.action_cap), dtype=np.float32)

        if self.use_cuda_graph and acts_np.shape[1] == self.action_cap and B <= self._h_packed.size(0):
            _, tv, gv, av, mv, pv = self.get_pinned_encoder_views(B)
            tv[:] = tiles_np
            gv[:] = gstate_np
            av[:] = acts_np
            mv[:] = mask_np
            pv[:] = present_np
            return self.infer_pinned(B).copy()

        t = torch.from_numpy(tiles_np).to(self.device)
        gs = torch.from_numpy(gstate_np).to(self.device)
        ac = torch.from_numpy(acts_np).to(self.device)
        mk = torch.from_numpy(mask_np).to(self.device)
        pr = torch.from_numpy(present_np).to(self.device)
        return self._forward_amp(t, gs, ac, mk, pr).cpu().numpy()


@dataclass
class HybridRolloutStats:
    neural_batches: int = 0
    neural_decisions: int = 0
    heuristic_decisions: int = 0


class LockstepHybridRolloutController:
    """Lockstep batched GPU Micro-Rollout for first ``k_neural_plies`` plies + heuristic tail.

    Integrates directly into ``evaluate_particle_batch_v8(..., rollout_controller=...)``.
    """
    def __init__(
        self,
        checkpoint_or_model,
        device=None,
        *,
        k_neural_plies: int = 4,
        temperature: float = 0.0,
        precision: str | None = None,
        use_cuda_graph: bool = True,
        seed: int = 20261210,
    ):
        if isinstance(checkpoint_or_model, V8MicroRolloutNet):
            model = checkpoint_or_model
            self.meta = {}
        else:
            model, self.meta = load_micro_rollout_checkpoint(checkpoint_or_model, map_location='cpu')
        self.runner = V8MicroRolloutRunner(
            model, device=device, precision=precision, use_cuda_graph=use_cuda_graph
        )
        self.k_neural_plies = int(k_neural_plies)
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self.rollout_stats = HybridRolloutStats()

    def _quick_forced_action(self, obs, suppress_ron: bool):
        """Fast O(1) check for 1-option states, TSUMO (6), or unsuppressed RON (4)."""
        legal = obs.legal_actions()
        if len(legal) == 1:
            return legal[0]
        ron_a = None
        non_ron = []
        for a in legal:
            t = int(a.action_type)
            if t == 6:
                return a
            if t == 4:
                if not suppress_ron and ron_a is None:
                    ron_a = a
            else:
                non_ron.append(a)
        if ron_a is not None:
            return ron_a
        if suppress_ron and len(non_ron) == 1:
            return non_ron[0]
        return None

    def _batch_choose_neural(self, queries: list[tuple]) -> list:
        """Run ONE batched GPU forward of ``V8MicroRolloutNet`` for all ``(obs, suppress_ron)``."""
        B = len(queries)
        if B == 0:
            return []
        A = self.runner.action_cap
        use_pin = (self.runner.use_cuda_graph and B <= self.runner._h_packed.size(0))
        if use_pin:
            _, tiles_b, gstate_b, acts_b, mask_b, pres_b = self.runner.get_pinned_encoder_views(B)
        else:
            tiles_b = np.zeros((B, 34, MICRO_TILE_CHANNELS), dtype=np.float32)
            gstate_b = np.zeros((B, MICRO_GLOBAL_SIZE), dtype=np.float32)
            acts_b = np.zeros((B, A, 86), dtype=np.float32)
            mask_b = np.zeros((B, A), dtype=bool)
            pres_b = np.zeros((B, 12), dtype=np.float32)
        rep_lists = []

        for i, (ob, sup_ron) in enumerate(queries):
            reps = encode_obs_for_micro_rollout(
                ob, tiles_b[i], gstate_b[i], acts_b[i], mask_b[i], pres_b[i],
                suppress_ron=sup_ron, action_cap=A,
            )
            rep_lists.append(reps)

        logits_b = self.runner.infer_pinned(B) if use_pin else self.runner.infer_batch_logits(
            tiles_b, gstate_b, acts_b, mask_b.astype(bool), pres_b
        )
        self.rollout_stats.neural_batches += 1
        self.rollout_stats.neural_decisions += B

        chosen = []
        temp = self.temperature
        for i, reps in enumerate(rep_lists):
            n_r = len(reps)
            if n_r == 0:
                chosen.append(queries[i][0].legal_actions()[0])
            elif n_r == 1 or temp <= 1e-6:
                best = int(np.argmax(logits_b[i, :n_r]))
                chosen.append(reps[best])
            else:
                row = logits_b[i, :n_r].astype(np.float64) / temp
                row -= row.max()
                p = np.exp(row)
                p /= p.sum()
                chosen.append(reps[int(self.rng.choice(n_r, p=p))])
        return chosen

    def run_lockstep(
        self,
        *,
        base_env,
        view,
        root_cands,
        plans,
        particles,
        particle_walls,
        cfg,
        stats,
        rem_frac: float,
        values: np.ndarray,
        valid_mask: np.ndarray,
        done_mask: np.ndarray,
        rb_tile_type: np.ndarray,
    ) -> list[tuple]:
        pid = view.player_id
        is_v3 = (cfg.search_version == 'v3')
        is_v2 = (cfg.search_version == 'v2')

        # 1. Initialize & step root across all M x K slots (collecting non-self root responses in batch)
        slots = []
        root_queries = []
        root_query_refs = []

        for m_idx, (_slot, cand_idx) in enumerate(root_cands):
            target_cand = view.candidates[cand_idx]
            plan_loss, followup_sig = plans.get(cand_idx, (0.0, None))
            if not np.isfinite(plan_loss):
                stats.root_plan_failures += 1
                continue
            just_discarded_tile = (
                target_cand.tile // 4
                if (is_v3 and target_cand.kind == 'discard' and target_cand.tile is not None)
                else -1
            )
            for k_idx, part in enumerate(particles):
                penv = base_env.clone()
                penv.hands = [list(h) for h in part.hands]
                penv.wall = list(particle_walls[k_idx])

                obs = {pl: ob for pl, ob in penv.get_observations().items() if ob.legal_actions()}
                stats.action_match_attempts += 1
                if pid not in obs:
                    stats.action_match_failures += 1
                    continue
                _ = obs[pid].new_events()
                matched_root = match_candidate_in_legal_v8(target_cand, obs[pid].legal_actions())
                if matched_root is None:
                    stats.action_match_failures += 1
                    continue

                root_acts = {pid: matched_root}
                for pl, ob in obs.items():
                    if pl == pid:
                        continue
                    if self.k_neural_plies > 0:
                        forced = self._quick_forced_action(ob, False)
                        if forced is not None:
                            root_acts[pl] = forced
                        else:
                            root_query_refs.append((len(slots), pl))
                            root_queries.append((ob, False))
                    else:
                        root_acts[pl] = fast_rollout_action_v8(
                            ob, defense_aware=(is_v2 or is_v3), shape_aware=is_v3, suppress_ron=False
                        )
                        self.rollout_stats.heuristic_decisions += 1

                slots.append({
                    'm_idx': m_idx,
                    'k_idx': k_idx,
                    'penv': penv,
                    'obs': obs,
                    'root_acts': root_acts,
                    'followup_sig': followup_sig,
                    'just_discarded_tile': just_discarded_tile,
                    'suppress_next_ron': False,
                    'acc_json': [],
                    'alive': True,
                })

        if root_queries:
            root_neural_acts = self._batch_choose_neural(root_queries)
            for (s_i, pl), act in zip(root_query_refs, root_neural_acts):
                slots[s_i]['root_acts'][pl] = act

        for st in slots:
            penv = st['penv']
            m_idx, k_idx = st['m_idx'], st['k_idx']
            obs = penv.step(st['root_acts'])
            if pid in obs:
                st['acc_json'].extend(obs[pid].new_events())
            stats.sim_steps += 1
            valid_mask[m_idx, k_idx] = True
            st['obs'] = obs
            jdt = st['just_discarded_tile']
            if jdt >= 0:
                rb_tile_type[m_idx, k_idx] = jdt
                if not penv.done() and penv.phase == Phase.WaitResponse:
                    st['suppress_next_ron'] = True
            if penv.done():
                st['alive'] = False

        # 2. Lockstep ply loop: plies 0 .. rollout_plies - 1
        for ply in range(cfg.rollout_plies):
            use_neural = (ply < self.k_neural_plies)
            ply_queries = []
            ply_refs = []
            step_ready = []

            for s_i, st in enumerate(slots):
                if not st['alive']:
                    continue
                penv = st['penv']
                if penv.done():
                    st['alive'] = False
                    continue
                obs = st['obs']
                sup_ron = st['suppress_next_ron']
                st['suppress_next_ron'] = False
                acts = {}
                opened_discard_tt = -1
                f_sig = st['followup_sig'] if ply == 0 else None

                for pl, ob in obs.items():
                    la = ob.legal_actions()
                    if not la:
                        continue
                    if ply == 0 and f_sig is not None and pl == pid:
                        f_act = next(
                            (a for a in la if int(a.action_type) == 0 and _tile_sig(a.tile) == f_sig),
                            None,
                        )
                        if f_act is not None:
                            acts[pl] = f_act
                            if is_v3:
                                opened_discard_tt = int(f_sig[0])
                            continue
                    if use_neural:
                        forced = self._quick_forced_action(ob, sup_ron)
                        if forced is not None:
                            acts[pl] = forced
                        else:
                            ply_refs.append((s_i, pl))
                            ply_queries.append((ob, sup_ron))
                    else:
                        acts[pl] = fast_rollout_action_v8(
                            ob, defense_aware=(is_v2 or is_v3), shape_aware=is_v3, suppress_ron=sup_ron
                        )
                        self.rollout_stats.heuristic_decisions += 1

                step_ready.append((s_i, acts, opened_discard_tt))

            if ply_queries:
                chosen_acts = self._batch_choose_neural(ply_queries)
                acts_by_slot = {s_i: acts for s_i, acts, _ in step_ready}
                for (s_i, pl), act in zip(ply_refs, chosen_acts):
                    acts_by_slot[s_i][pl] = act

            for s_i, acts, opened_discard_tt in step_ready:
                st = slots[s_i]
                if not acts:
                    st['alive'] = False
                    continue
                penv = st['penv']
                obs = penv.step(acts)
                if pid in obs:
                    st['acc_json'].extend(obs[pid].new_events())
                stats.sim_steps += 1
                st['obs'] = obs
                if opened_discard_tt >= 0:
                    rb_tile_type[st['m_idx'], st['k_idx']] = opened_discard_tt
                    if not penv.done() and penv.phase == Phase.WaitResponse:
                        st['suppress_next_ron'] = True
                if penv.done():
                    st['alive'] = False

        # 3. Collect terminal values or advance up to 3 extra plies to reach pid's next clean turn
        leaf_records = []
        for st in slots:
            m_idx, k_idx = st['m_idx'], st['k_idx']
            penv = st['penv']
            obs = st['obs']
            if penv.done():
                done_mask[m_idx, k_idx] = True
                values[m_idx, k_idx] = _scores_to_rank_utility(penv.scores(), pid, rem_frac)
            elif pid in obs and obs[pid].legal_actions():
                leaf_records.append((m_idx, k_idx, obs[pid], st['acc_json']))
            else:
                extra = 0
                sup_ron = st['suppress_next_ron']
                while not penv.done() and pid not in obs and extra < 3:
                    acts = {
                        pl: fast_rollout_action_v8(
                            ob, defense_aware=(is_v2 or is_v3), shape_aware=is_v3, suppress_ron=sup_ron
                        )
                        for pl, ob in obs.items() if ob.legal_actions()
                    }
                    sup_ron = False
                    if not acts:
                        break
                    obs = penv.step(acts)
                    if pid in obs:
                        st['acc_json'].extend(obs[pid].new_events())
                    stats.sim_steps += 1
                    extra += 1
                if not penv.done() and pid in obs and obs[pid].legal_actions():
                    leaf_records.append((m_idx, k_idx, obs[pid], st['acc_json']))
                else:
                    done_mask[m_idx, k_idx] = penv.done()
                    values[m_idx, k_idx] = _scores_to_rank_utility(penv.scores(), pid, rem_frac)

        return leaf_records
