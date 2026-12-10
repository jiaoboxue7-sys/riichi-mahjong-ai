"""Supervised multi-task trainer for v7 Dual-Stream Policy + Neural Belief Engine.

Designed to run smoothly on a local RTX 4060 (8GB VRAM) with BF16/FP16 AMP,
and scale seamlessly to full 5,000-game Tenhou Houou datasets or multi-GPU cloud.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from v7_augment import augment_v7_batch
from v7_calibrate import calibration_sidecar_path, fit_calibration_on_loader
from v7_dataset import DEFAULT_OUT as DEFAULT_DATA, V7ShardDataset, collate_v7, list_split_games
from v7_model import V7DualStreamModel, compute_v7_losses, load_v7_checkpoint, save_v7_checkpoint

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / 'v7_runs' / 'pilot_v1'


def binary_auroc(probs, targets):
    """Exact rank-based AUROC in pure NumPy (no sklearn dependency)."""
    probs = np.asarray(probs, dtype=np.float64).ravel()
    targets = np.asarray(targets, dtype=np.int64).ravel()
    n_pos = int(targets.sum())
    n_neg = len(targets) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(probs, kind='mergesort')
    sorted_t = targets[order]
    sorted_p = probs[order]
    # Handle ties with average ranks
    ranks = np.arange(1, len(probs) + 1, dtype=np.float64)
    # Vectorized tie averaging
    diff = np.empty(len(probs) + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = sorted_p[1:] != sorted_p[:-1]
    edges = np.flatnonzero(diff)
    for s, e in zip(edges[:-1], edges[1:]):
        if e - s > 1:
            ranks[s:e] = 0.5 * (s + 1 + e)
    pos_rank_sum = ranks[sorted_t == 1].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def expected_calibration_error(probs, targets, n_bins=15):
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


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype):
    model.eval()
    sums = {}
    n_samples = 0
    tenpai_p, tenpai_y = [], []
    wait_p, wait_y = [], []

    for batch in loader:
        bs = batch['labels'].size(0)
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda'), dtype=amp_dtype):
            out = model(
                batch_dev['tiles'], batch_dev['global_state'],
                batch_dev['events'], batch_dev['event_mask'],
                batch_dev['actions'], batch_dev['action_mask'],
            )
            _, metrics = compute_v7_losses(out, batch_dev)
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v * bs
        n_samples += bs
        tenpai_p.append(out['tenpai_logits'].float().sigmoid().cpu().numpy())
        tenpai_y.append(batch['opp_tenpai'].numpy())
        # Subsample wait eval evenly if huge to keep validation super fast
        wait_p.append(out['wait_logits'].float().sigmoid().cpu().numpy())
        wait_y.append(batch['opp_ron_waits'].numpy())

    avg = {k: v / max(1, n_samples) for k, v in sums.items()}
    tp = np.concatenate(tenpai_p, axis=0)
    ty = np.concatenate(tenpai_y, axis=0)
    wp = np.concatenate(wait_p, axis=0)
    wy = np.concatenate(wait_y, axis=0)

    avg['tenpai_auroc'] = binary_auroc(tp, ty)
    avg['tenpai_brier'] = float(np.mean((tp - ty) ** 2))
    avg['tenpai_ece'] = expected_calibration_error(tp, ty)
    avg['wait_auroc'] = binary_auroc(wp, wy)
    avg['wait_brier'] = float(np.mean((wp - wy) ** 2))
    avg['wait_ece'] = expected_calibration_error(wp, wy)
    # Composite MIBS selection score combining System-1 policy + belief/value calibration
    ece_excess = max(0.0, avg['tenpai_ece'] - 0.02) + 5.0 * max(0.0, avg['wait_ece'] - 0.002)
    avg['joint_score'] = float(
        avg['policy']
        + 0.5 * avg['tenpai']
        + 10.0 * avg['wait']
        + 0.3 * avg['bucket']
        + 0.25 * avg['owner']
        + 0.2 * avg['delta']
        + 2.0 * ece_excess
    )
    return avg


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    amp_dtype = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_games = list_split_games(args.data, 'train', max_games=args.max_train_games)
    total_train_samples = sum(cnt for _, cnt in train_games)
    val_ds = V7ShardDataset(args.data, 'validation', max_games=args.max_val_games)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
        collate_fn=collate_v7, drop_last=False,
    )

    model = V7DualStreamModel(
        width=args.width,
        event_layers=args.event_layers,
        spatial_layers=args.spatial_layers,
        num_heads=args.heads,
        dropout=args.dropout,
        ffn_mult=args.ffn_mult,
    ).to(device)

    chunk_games = args.chunk_games if args.chunk_games and args.chunk_games > 0 else len(train_games)
    est_steps_per_epoch = int(math.ceil(total_train_samples / args.batch_size))
    total_steps = max(1, est_steps_per_epoch * args.epochs)
    warmup = min(max(10, total_steps // 20), total_steps)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and amp_dtype == torch.float16))

    history = []
    best_val_policy = float('inf')
    best_val_joint = float('inf')
    start_epoch = 1
    start_chunk = 0
    global_step = 0

    state_path = out_dir / 'trainer_state.pt'
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['optimizer'])
        sched.load_state_dict(st['scheduler'])
        if 'scaler' in st:
            scaler.load_state_dict(st['scaler'])
        history = st.get('history', [])
        best_val_policy = float(st.get('best_val_policy', float('inf')))
        best_val_joint = float(st.get('best_val_joint', float('inf')))
        start_epoch = int(st['next_epoch'])
        start_chunk = int(st['next_chunk'])
        global_step = int(st['global_step'])
        print(
            f'RESUMED from {state_path}: next_epoch={start_epoch} next_chunk={start_chunk} '
            f'global_step={global_step} best_val_policy={best_val_policy:.4f}',
            flush=True,
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f'V7DualStreamModel params={n_params:,} device={device} amp={amp_dtype} '
        f'train_games={len(train_games)} ({total_train_samples:,} samples) '
        f'chunk_games={chunk_games} augment_suits={args.augment_suits} '
        f'val_samples={len(val_ds):,}',
        flush=True,
    )

    game_ids_all = [gid for gid, _ in train_games]
    num_chunks = int(math.ceil(len(game_ids_all) / chunk_games))

    for epoch in range(start_epoch, args.epochs + 1):
        rng_ep = np.random.default_rng(args.seed + epoch * 10007)
        perm_ids = [game_ids_all[i] for i in rng_ep.permutation(len(game_ids_all))]

        t_epoch = time.perf_counter()
        running = {}
        seen = 0
        ep_steps = 0
        first_chunk = start_chunk if epoch == start_epoch else 0

        for c_idx in range(first_chunk, num_chunks):
            chunk_ids = perm_ids[c_idx * chunk_games:(c_idx + 1) * chunk_games]
            t_load = time.perf_counter()
            chunk_ds = V7ShardDataset(args.data, 'train', game_ids=chunk_ids)
            chunk_loader = DataLoader(
                chunk_ds, batch_size=args.batch_size, shuffle=True,
                num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
                collate_fn=collate_v7, drop_last=False,
            )
            load_s = time.perf_counter() - t_load

            model.train()
            t_chunk = time.perf_counter()
            chunk_seen = 0
            for batch in chunk_loader:
                bs = batch['labels'].size(0)
                batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                if args.augment_suits:
                    batch_dev = augment_v7_batch(batch_dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=(device.type == 'cuda'), dtype=amp_dtype):
                    out = model(
                        batch_dev['tiles'], batch_dev['global_state'],
                        batch_dev['events'], batch_dev['event_mask'],
                        batch_dev['actions'], batch_dev['action_mask'],
                    )
                    loss, metrics = compute_v7_losses(out, batch_dev)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                global_step += 1
                ep_steps += 1

                for k, v in metrics.items():
                    running[k] = running.get(k, 0.0) + v * bs
                seen += bs
                chunk_seen += bs
                if args.max_steps_per_epoch and ep_steps >= args.max_steps_per_epoch:
                    break
                if ep_steps % 200 == 0:
                    dt_c = time.perf_counter() - t_chunk
                    print(
                        f'epoch={epoch} chunk={c_idx+1}/{num_chunks} step={ep_steps} '
                        f'loss={running["loss"]/seen:.4f} pol={running["policy"]/seen:.4f} '
                        f'top1={running["top1"]/seen:.4f} ({chunk_seen/max(dt_c,1e-6):.0f} samp/s, load={load_s:.1f}s)',
                        flush=True,
                    )

            del chunk_loader, chunk_ds
            gc.collect()

            is_last_chunk = (c_idx + 1 == num_chunks) or (args.max_steps_per_epoch and ep_steps >= args.max_steps_per_epoch)
            should_val = is_last_chunk or (args.val_every_chunks > 0 and (c_idx + 1) % args.val_every_chunks == 0)

            next_ep = epoch + 1 if is_last_chunk else epoch
            next_ch = 0 if is_last_chunk else (c_idx + 1)

            if should_val:
                train_avg = {k: v / max(1, seen) for k, v in running.items()}
                val_avg = evaluate(model, val_loader, device, amp_dtype)
                dt = time.perf_counter() - t_epoch
                row = {
                    'epoch': epoch,
                    'chunk': c_idx + 1,
                    'num_chunks': num_chunks,
                    'global_step': global_step,
                    'elapsed_sec': round(dt, 2),
                    'lr': opt.param_groups[0]['lr'],
                    'train': train_avg,
                    'val': val_avg,
                }
                history.append(row)
                (out_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf8')
                print(
                    f"[Epoch {epoch}/{args.epochs} chunk {c_idx+1}/{num_chunks} {dt:.1f}s] "
                    f"val_pol={val_avg['policy']:.4f} val_top1={val_avg['top1']:.4f} "
                    f"tenpai_auc={val_avg['tenpai_auroc']:.4f} (ece={val_avg['tenpai_ece']:.4f}) "
                    f"wait_auc={val_avg['wait_auroc']:.4f} (ece={val_avg['wait_ece']:.4f}) "
                    f"owner={val_avg['owner']:.4f} rank={val_avg['rank']:.4f}",
                    flush=True,
                )
                save_v7_checkpoint(model, out_dir / 'last.pt', epoch=epoch, chunk=c_idx + 1, val_metrics=val_avg)
                if val_avg['policy'] < best_val_policy:
                    best_val_policy = val_avg['policy']
                    save_v7_checkpoint(model, out_dir / 'best_policy.pt', epoch=epoch, chunk=c_idx + 1, val_metrics=val_avg)
                if val_avg['joint_score'] < best_val_joint:
                    best_val_joint = val_avg['joint_score']
                    save_v7_checkpoint(model, out_dir / 'best.pt', epoch=epoch, chunk=c_idx + 1, val_metrics=val_avg)

            # Atomic resumable trainer state after every chunk
            tmp_st = state_path.with_suffix('.tmp.pt')
            torch.save({
                'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'optimizer': opt.state_dict(),
                'scheduler': sched.state_dict(),
                'scaler': scaler.state_dict(),
                'history': history,
                'best_val_policy': best_val_policy,
                'best_val_joint': best_val_joint,
                'next_epoch': next_ep,
                'next_chunk': next_ch,
                'global_step': global_step,
            }, tmp_st)
            tmp_st.replace(state_path)

            if is_last_chunk:
                break

    best_ckpt = out_dir / 'best.pt'
    if best_ckpt.is_file():
        cal_model, cal_meta = load_v7_checkpoint(best_ckpt, map_location=device)
        cal, diag = fit_calibration_on_loader(cal_model, val_loader, device, amp_dtype=amp_dtype)
        cal_meta.pop('format', None)
        cal_meta.pop('config', None)
        cal_meta['calibration'] = cal
        save_v7_checkpoint(cal_model, best_ckpt, **cal_meta)
        sidecar = calibration_sidecar_path(best_ckpt)
        sidecar.write_text(json.dumps({'checkpoint': str(best_ckpt.resolve()), 'calibration': cal, 'diagnostics': diag}, indent=2), encoding='utf8')
        print(
            f"CALIBRATED best.pt: tenpai_ece {diag['tenpai']['ece_before']:.4f}->{diag['tenpai']['ece_after']:.4f} "
            f"wait_ece {diag['wait']['ece_before']:.4f}->{diag['wait']['ece_after']:.4f}",
            flush=True,
        )
    print(
        f'TRAINING DONE. Best val_joint={best_val_joint:.4f} Best val_policy={best_val_policy:.4f}',
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--out', type=Path, default=DEFAULT_RUN)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--event-layers', type=int, default=4)
    p.add_argument('--spatial-layers', type=int, default=6)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--ffn-mult', type=int, default=2)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--chunk-games', type=int, default=250, help='Games loaded per RAM-bounded chunk (0=all)')
    p.add_argument('--val-every-chunks', type=int, default=4, help='Run validation every N chunks (0=epoch end only)')
    p.add_argument('--resume', action='store_true', help='Resume from out/trainer_state.pt if present')
    p.add_argument('--max-train-games', type=int, default=None)
    p.add_argument('--max-val-games', type=int, default=None)
    p.add_argument('--max-steps-per-epoch', type=int, default=None)
    p.add_argument('--seed', type=int, default=20261209)
    p.add_argument('--augment-suits', action='store_true', help='Enable 6x suit-permutation symmetry augmentation')
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()
    train(args)


if __name__ == '__main__':
    main()
