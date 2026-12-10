"""Zero-leakage online inference agent and belief inspector for v7 models."""
from dataclasses import dataclass
import numpy as np
import torch

from env_adapter import public_history
from v6_policy import FEATURE_V1, FEATURE_V2, derive_actions
from v7_calibrate import resolve_calibration
from v7_features import encode_v7
from v7_model import load_v7_checkpoint


@dataclass
class V7DecisionInfo:
    chosen_index: int
    indices: tuple[int, ...]
    margin: float
    policy_probs: np.ndarray       # (N_candidates,)
    tenpai_prob: np.ndarray        # (3,)
    wait_prob: np.ndarray          # (3, 34)
    ron_bucket_prob: np.ndarray    # (3, 6)
    owner_prob: np.ndarray         # (34, 4) [opp1, opp2, opp3, wall]
    rank_prob: np.ndarray          # (4,)
    delta_pred: float


class V7System1Agent:
    """Pure System-1 v7 agent with full explicit belief output.

    Strictly zero-leakage: accepts only DecisionView and optional whitelisted
    public history (via env_adapter.public_history).
    """
    def __init__(self, checkpoint, device=None, use_calibration=True):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.model, self.meta = load_v7_checkpoint(checkpoint, map_location=self.device)
        self.model.eval()
        self.calibration = resolve_calibration(checkpoint, self.meta, use_calibration=use_calibration)

    @torch.inference_mode()
    def evaluate_view(self, view, mjai_log=None):
        full_pub = public_history(mjai_log) if mjai_log is not None else None
        enc = encode_v7(view, full_public_events=full_pub)

        tiles = torch.from_numpy(enc.tiles).unsqueeze(0).to(self.device)
        gstate = torch.from_numpy(enc.global_state).unsqueeze(0).to(self.device)
        events = torch.from_numpy(enc.events).long().unsqueeze(0).to(self.device)
        ev_mask = torch.from_numpy(enc.event_mask).unsqueeze(0).to(self.device)
        acts_v1 = torch.from_numpy(enc.actions).unsqueeze(0).to(self.device)
        act_mask = torch.ones((1, len(enc.actions)), dtype=torch.bool, device=self.device)
        acts_v2, _ = derive_actions(acts_v1, act_mask, source_schema=FEATURE_V1, target_schema=FEATURE_V2)

        out = self.model(tiles, gstate, events, ev_mask, acts_v2, act_mask)
        logits = out['policy_logits'][0].float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        best_slot = int(logits.argmax().item())
        if len(logits) >= 2:
            top2 = torch.topk(logits, 2).values
            margin = float((top2[0] - top2[1]).item())
        else:
            margin = float('inf')

        cal = self.calibration
        tp_logits = out['tenpai_logits'][0].float() / cal['T_tenpai'] + cal['b_tenpai']
        wt_logits = out['wait_logits'][0].float() / cal['T_wait'] + cal['b_wait']
        bk_logits = out['ron_bucket_logits'][0].float() / cal['T_ron_bucket']
        ow_logits = out['owner_logits'][0].float() / cal['T_owner']
        rk_logits = out['rank_logits'][0].float() / cal['T_rank']

        return V7DecisionInfo(
            chosen_index=enc.indices[best_slot],
            indices=enc.indices,
            margin=margin,
            policy_probs=probs,
            tenpai_prob=tp_logits.sigmoid().cpu().numpy(),
            wait_prob=wt_logits.sigmoid().cpu().numpy(),
            ron_bucket_prob=torch.softmax(bk_logits, dim=-1).cpu().numpy(),
            owner_prob=torch.softmax(ow_logits, dim=-1).cpu().numpy(),
            rank_prob=torch.softmax(rk_logits, dim=-1).cpu().numpy(),
            delta_pred=float(out['delta_pred'][0].float().item()),
        )

    def choose(self, view, mjai_log=None):
        return self.evaluate_view(view, mjai_log=mjai_log).chosen_index
