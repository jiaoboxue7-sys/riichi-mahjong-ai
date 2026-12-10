"""Post-hoc validation calibration for v7 Neural Belief & Value heads.

Fits strictly proper scoring-rule calibration parameters on the validation split:
  - Platt / logistic temperature + intercept (z / T + b) for binary heads
    (`tenpai_logits`, `wait_logits`) so marginal base rates and tail probabilities
    are simultaneously calibrated without base-rate distortion.
  - Temperature scaling (z / T) for categorical heads (`ron_bucket_logits`,
    `owner_logits`, `rank_logits`).

Saves `<checkpoint_stem>.calibration.json` and optionally embeds `calibration`
into checkpoint metadata so `V7System1Agent` applies it automatically.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from v7_dataset import DEFAULT_OUT as DEFAULT_DATA, V7ShardDataset, collate_v7
from v7_model import load_v7_checkpoint, save_v7_checkpoint

IDENTITY_CALIBRATION = {
    'T_tenpai': 1.0,
    'b_tenpai': 0.0,
    'T_wait': 1.0,
    'b_wait': 0.0,
    'T_ron_bucket': 1.0,
    'T_owner': 1.0,
    'T_rank': 1.0,
}


def calibration_sidecar_path(checkpoint_path):
    p = Path(checkpoint_path)
    return p.with_suffix('.calibration.json')


def resolve_calibration(checkpoint_path, meta=None, use_calibration=True):
    """Resolve calibration dict from checkpoint metadata or sibling sidecar JSON."""
    cal = dict(IDENTITY_CALIBRATION)
    if not use_calibration:
        return cal
    if meta and isinstance(meta.get('calibration'), dict):
        for k in IDENTITY_CALIBRATION:
            if k in meta['calibration']:
                cal[k] = float(meta['calibration'][k])
        return cal
    if checkpoint_path is not None:
        sidecar = calibration_sidecar_path(checkpoint_path)
        if sidecar.is_file():
            raw = json.loads(sidecar.read_text(encoding='utf8'))
            params = raw.get('calibration', raw)
            for k in IDENTITY_CALIBRATION:
                if k in params:
                    cal[k] = float(params[k])
    return cal


def expected_calibration_error_np(probs, targets, n_bins=15):
    probs = np.asarray(probs, dtype=np.float64).ravel()
    targets = np.asarray(targets, dtype=np.float64).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(probs[mask].mean()) - float(targets[mask].mean()))
    return float(ece)


def _fit_binary_platt(logits_flat, targets_flat):
    """Fit (T, b) minimizing BCE(logits / T + b, targets) with T > 0 via L-BFGS."""
    z = logits_flat.detach().double().cpu()
    y = targets_flat.detach().double().cpu()
    log_T = torch.zeros((), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_T, bias], lr=0.5, max_iter=80, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        inv_T = torch.exp(-log_T.clamp(-2.5, 2.5))
        loss = F.binary_cross_entropy_with_logits(z * inv_T + bias, y)
        loss.backward()
        return loss

    before_nll = float(F.binary_cross_entropy_with_logits(z, y).item())
    opt.step(closure)
    T = float(torch.exp(log_T.detach().clamp(-2.5, 2.5)).item())
    b = float(bias.detach().item())
    z_cal = z / T + b
    after_nll = float(F.binary_cross_entropy_with_logits(z_cal, y).item())
    if after_nll > before_nll:
        return 1.0, 0.0, before_nll, before_nll
    return T, b, before_nll, after_nll


def _fit_multiclass_temp(logits_2d, targets_1d):
    """Fit T > 0 minimizing CE(logits / T, targets)."""
    z = logits_2d.detach().double().cpu()
    y = targets_1d.detach().long().cpu()
    log_T = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.5, max_iter=60, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        inv_T = torch.exp(-log_T.clamp(-2.5, 2.5))
        loss = F.cross_entropy(z * inv_T, y)
        loss.backward()
        return loss

    before_nll = float(F.cross_entropy(z, y).item())
    opt.step(closure)
    T = float(torch.exp(log_T.detach().clamp(-2.5, 2.5)).item())
    after_nll = float(F.cross_entropy(z / T, y).item())
    if after_nll > before_nll:
        return 1.0, before_nll, before_nll
    return T, before_nll, after_nll


def _fit_owner_temp(owner_logits, target_counts):
    """Fit T > 0 minimizing multinomial NLL on tile ownership counts."""
    z = owner_logits.detach().double().cpu()
    c = target_counts.detach().double().cpu()
    denom = c.sum().clamp(min=1.0)
    log_T = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.5, max_iter=60, line_search_fn='strong_wolfe')

    def nll_at(inv_T):
        log_p = F.log_softmax(z * inv_T, dim=-1)
        return -(c * log_p).sum() / denom

    def closure():
        opt.zero_grad()
        inv_T = torch.exp(-log_T.clamp(-2.5, 2.5))
        loss = nll_at(inv_T)
        loss.backward()
        return loss

    before_nll = float(nll_at(1.0).item())
    opt.step(closure)
    T = float(torch.exp(log_T.detach().clamp(-2.5, 2.5)).item())
    after_nll = float(nll_at(1.0 / T).item())
    if after_nll > before_nll:
        return 1.0, before_nll, before_nll
    return T, before_nll, after_nll


@torch.no_grad()
def fit_calibration_on_loader(model, loader, device, amp_dtype=torch.bfloat16):
    """Collect validation logits and fit post-hoc calibration parameters."""
    model.eval()
    tenpai_z, tenpai_y = [], []
    wait_z, wait_y = [], []
    bucket_z, bucket_y = [], []
    owner_z, owner_c = [], []
    rank_z, rank_y = [], []

    for batch in loader:
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda'), dtype=amp_dtype):
            out = model(
                batch_dev['tiles'], batch_dev['global_state'],
                batch_dev['events'], batch_dev['event_mask'],
                batch_dev['actions'], batch_dev['action_mask'],
            )
        tenpai_z.append(out['tenpai_logits'].float().cpu())
        tenpai_y.append(batch['opp_tenpai'].float())
        wait_z.append(out['wait_logits'].float().cpu())
        wait_y.append(batch['opp_ron_waits'].float())
        bucket_z.append(out['ron_bucket_logits'].float().reshape(-1, 6).cpu())
        bucket_y.append(batch['opp_ron_bucket'].reshape(-1).long())

        vis = torch.round(batch['tiles'][:, :, 20].float() * 4.0).clamp(0, 4)
        unk = (4.0 - vis).clamp(min=0.0)
        opp_c = batch['opp_hand_counts'].float()
        wall_c = (unk - opp_c.sum(dim=1)).clamp(min=0.0)
        t_counts = torch.cat((opp_c.transpose(1, 2), wall_c.unsqueeze(-1)), dim=-1)
        # Subsample owner rows evenly to bound memory on huge validation sets
        owner_z.append(out['owner_logits'].float().cpu()[::4])
        owner_c.append(t_counts[::4])

        rank_z.append(out['rank_logits'].float().cpu())
        rank_y.append(batch['final_ranks'].long())

    tz = torch.cat(tenpai_z, dim=0).reshape(-1)
    ty = torch.cat(tenpai_y, dim=0).reshape(-1)
    wz = torch.cat(wait_z, dim=0).reshape(-1)
    wy = torch.cat(wait_y, dim=0).reshape(-1)
    bz = torch.cat(bucket_z, dim=0)
    by = torch.cat(bucket_y, dim=0)
    oz = torch.cat(owner_z, dim=0)
    oc = torch.cat(owner_c, dim=0)
    rz = torch.cat(rank_z, dim=0)
    ry = torch.cat(rank_y, dim=0)

    T_tp, b_tp, tp_nll0, tp_nll1 = _fit_binary_platt(tz, ty)
    T_wt, b_wt, wt_nll0, wt_nll1 = _fit_binary_platt(wz, wy)
    T_bk, bk_nll0, bk_nll1 = _fit_multiclass_temp(bz, by)
    T_ow, ow_nll0, ow_nll1 = _fit_owner_temp(oz, oc)
    T_rk, rk_nll0, rk_nll1 = _fit_multiclass_temp(rz, ry)

    tp_p0 = torch.sigmoid(tz.double()).numpy()
    tp_p1 = torch.sigmoid(tz.double() / T_tp + b_tp).numpy()
    ty_np = ty.double().numpy()

    wt_p0 = torch.sigmoid(wz.double()).numpy()
    wt_p1 = torch.sigmoid(wz.double() / T_wt + b_wt).numpy()
    wy_np = wy.double().numpy()

    calibration = {
        'T_tenpai': round(T_tp, 6),
        'b_tenpai': round(b_tp, 6),
        'T_wait': round(T_wt, 6),
        'b_wait': round(b_wt, 6),
        'T_ron_bucket': round(T_bk, 6),
        'T_owner': round(T_ow, 6),
        'T_rank': round(T_rk, 6),
    }
    diagnostics = {
        'val_samples': int(rz.size(0)),
        'tenpai': {
            'nll_before': tp_nll0,
            'nll_after': tp_nll1,
            'brier_before': float(np.mean((tp_p0 - ty_np) ** 2)),
            'brier_after': float(np.mean((tp_p1 - ty_np) ** 2)),
            'ece_before': expected_calibration_error_np(tp_p0, ty_np),
            'ece_after': expected_calibration_error_np(tp_p1, ty_np),
            'mean_pred_before': float(tp_p0.mean()),
            'mean_pred_after': float(tp_p1.mean()),
            'mean_true': float(ty_np.mean()),
        },
        'wait': {
            'nll_before': wt_nll0,
            'nll_after': wt_nll1,
            'brier_before': float(np.mean((wt_p0 - wy_np) ** 2)),
            'brier_after': float(np.mean((wt_p1 - wy_np) ** 2)),
            'ece_before': expected_calibration_error_np(wt_p0, wy_np),
            'ece_after': expected_calibration_error_np(wt_p1, wy_np),
        },
        'ron_bucket': {'nll_before': bk_nll0, 'nll_after': bk_nll1},
        'owner': {'nll_before': ow_nll0, 'nll_after': ow_nll1},
        'rank': {'nll_before': rk_nll0, 'nll_after': rk_nll1},
    }
    return calibration, diagnostics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--embed-in-checkpoint', action='store_true',
                   help='Also write calibration dict directly into checkpoint metadata')
    p.add_argument('--device', type=str, default=None)
    args = p.parse_args()

    dev_str = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(dev_str)
    amp_dtype = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16

    model, meta = load_v7_checkpoint(args.checkpoint, map_location=device)
    val_ds = V7ShardDataset(args.data, 'validation')
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == 'cuda'),
        collate_fn=collate_v7, drop_last=False,
    )
    cal, diag = fit_calibration_on_loader(model, val_loader, device, amp_dtype=amp_dtype)
    payload = {
        'checkpoint': str(args.checkpoint.resolve()),
        'calibration': cal,
        'diagnostics': diag,
    }
    sidecar = calibration_sidecar_path(args.checkpoint)
    sidecar.write_text(json.dumps(payload, indent=2), encoding='utf8')
    if args.embed_in_checkpoint:
        new_meta = dict(meta)
        new_meta.pop('format', None)
        new_meta.pop('config', None)
        new_meta['calibration'] = cal
        save_v7_checkpoint(model, args.checkpoint, **new_meta)
    print('CALIBRATION:', json.dumps(cal, indent=2), flush=True)
    print('DIAGNOSTICS:', json.dumps(diag, indent=2), flush=True)
    print('Saved:', sidecar, flush=True)


if __name__ == '__main__':
    main()
