"""Resumable Teacher-Student Knowledge Distillation Trainer for V8MicroRolloutNet.

Distills the 10.28M-param 80.11% V7DualStreamModel Teacher (plus human ground-truth
actions & round score delta auxiliary target) into the ~0.51M-param V8MicroRolloutNet
over ``v7_data`` with 6x suit-permutation symmetry augmentation.

Supports chunk-level checkpointing and ``--resume`` for safe interruption & restart.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import env_adapter  # noqa: F401
from v7_augment import augment_v7_batch
from v7_dataset import V7ShardDataset, collate_v7, list_split_games
from v7_model import load_v7_checkpoint
from v8_micro_rollout import V8MicroRolloutNet, save_micro_rollout_checkpoint


def masked_kd_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      action_mask: torch.Tensor, temp: float = 1.5) -> torch.Tensor:
    """Exact masked KL(p_teacher(T) || p_student(T)) * T^2 handling -inf padding cleanly."""
    s_scaled = (student_logits / temp).masked_fill(~action_mask, -1e9)
    t_scaled = (teacher_logits / temp).masked_fill(~action_mask, -1e9)
    log_p_s = F.log_softmax(s_scaled, dim=-1).masked_fill(~action_mask, 0.0)
    log_p_t = F.log_softmax(t_scaled, dim=-1).masked_fill(~action_mask, 0.0)
    p_t = torch.softmax(t_scaled, dim=-1).masked_fill(~action_mask, 0.0)
    kl_per_row = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    return kl_per_row.mean() * (temp * temp)


@torch.inference_mode()
def evaluate_micro_val(student: V8MicroRolloutNet, teacher, val_loader: DataLoader,
                       device: torch.device, temp: float = 1.5) -> dict:
    student.eval()
    n_tot = 0
    ce_sum = 0.0
    kd_sum = 0.0
    human_hit = 0
    teacher_hit = 0
    amp_dt = torch.bfloat16 if device.type == 'cuda' else torch.float32

    for batch in val_loader:
        B = batch['tiles'].size(0)
        tiles = batch['tiles'].to(device, non_blocking=True)
        gstate = batch['global_state'].to(device, non_blocking=True)
        actions = batch['actions'].to(device, non_blocking=True)
        act_mask = batch['action_mask'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)

        with torch.autocast(device.type, dtype=amp_dt, enabled=(device.type == 'cuda')):
            s_logits = student(tiles, gstate, actions, act_mask, return_aux=False)
        ce = F.cross_entropy(s_logits, labels)
        s_pred = s_logits.argmax(dim=-1)
        human_hit += int((s_pred == labels).sum().item())
        ce_sum += float(ce.item()) * B

        if teacher is not None:
            events = batch['events'].to(device, non_blocking=True)
            ev_mask = batch['event_mask'].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dt, enabled=(device.type == 'cuda')):
                t_out = teacher(tiles, gstate, events, ev_mask, actions, act_mask)
            t_logits = t_out['policy_logits'].float()
            kd = masked_kd_kl_loss(s_logits, t_logits, act_mask, temp=temp)
            kd_sum += float(kd.item()) * B
            teacher_hit += int((s_pred == t_logits.argmax(dim=-1)).sum().item())
        n_tot += B

    return {
        'samples': n_tot,
        'val_ce': ce_sum / max(1, n_tot),
        'val_kd': kd_sum / max(1, n_tot) if teacher is not None else 0.0,
        'val_human_top1': human_hit / max(1, n_tot),
        'val_teacher_agree': teacher_hit / max(1, n_tot) if teacher is not None else 0.0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('v7_data'))
    p.add_argument('--teacher', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'))
    p.add_argument('--no-teacher', action='store_true')
    p.add_argument('--out', type=Path, default=Path('v8_runs/micro_rollout_5000g'))
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=6e-4)
    p.add_argument('--kd-alpha', type=float, default=0.75)
    p.add_argument('--temp', type=float, default=1.5)
    p.add_argument('--chunk-games', type=int, default=250)
    p.add_argument('--max-train-games', type=int, default=None)
    p.add_argument('--max-val-games', type=int, default=None)
    p.add_argument('--val-every-chunks', type=int, default=5)
    p.add_argument('--augment-suits', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--seed', type=int, default=20261210)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    teacher = None
    if not args.no_teacher and args.teacher.is_file():
        teacher, _ = load_v7_checkpoint(args.teacher, map_location=device)
        teacher.eval()
        for par in teacher.parameters():
            par.requires_grad_(False)
        print(f'[MicroDistill] Loaded frozen Teacher: {args.teacher}', flush=True)

    student = V8MicroRolloutNet(width=args.width, num_layers=args.layers, num_heads=args.heads).to(device)
    n_params = sum(par.numel() for par in student.parameters())
    print(f'[MicroDistill] Student params: {n_params:,} ({n_params/1e6:.3f}M) on {device}', flush=True)

    train_entries = list_split_games(args.data, 'train', max_games=args.max_train_games)
    train_ids = [gid for gid, _ in train_entries]
    num_chunks = math.ceil(len(train_ids) / args.chunk_games)
    total_samples_per_epoch = sum(cnt for _, cnt in train_entries)
    total_steps = max(1, args.epochs * math.ceil(total_samples_per_epoch / args.batch_size))

    val_ds = V7ShardDataset(args.data, 'validation', max_games=args.max_val_games)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_v7)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)

    start_epoch = 1
    start_chunk = 0
    global_step = 0
    best_val_ce = float('inf')
    history = []
    state_path = args.out / 'trainer_state.pt'

    if args.resume and state_path.is_file():
        st = torch.load(state_path, map_location=device, weights_only=False)
        student.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        start_epoch = int(st['epoch'])
        start_chunk = int(st['next_chunk'])
        global_step = int(st['global_step'])
        best_val_ce = float(st['best_val_ce'])
        history = list(st.get('history', []))
        if start_chunk >= num_chunks:
            start_epoch += 1
            start_chunk = 0
        print(f'[MicroDistill] Resumed at epoch={start_epoch} chunk={start_chunk+1}/{num_chunks} step={global_step}',
              flush=True)

    t0 = time.perf_counter()
    amp_dt = torch.bfloat16 if device.type == 'cuda' else torch.float32

    for epoch in range(start_epoch, args.epochs + 1):
        rng = np.random.default_rng(args.seed + epoch * 997)
        perm_ids = list(train_ids)
        rng.shuffle(perm_ids)

        c_begin = start_chunk if epoch == start_epoch else 0
        for c_idx in range(c_begin, num_chunks):
            chunk_ids = perm_ids[c_idx * args.chunk_games:(c_idx + 1) * args.chunk_games]
            ds = V7ShardDataset(args.data, 'train', game_ids=chunk_ids)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_v7)

            student.train()
            loss_acc = 0.0
            hit_acc = 0
            samp_acc = 0

            for batch in loader:
                if args.augment_suits:
                    batch = augment_v7_batch(batch)
                B = batch['tiles'].size(0)
                tiles = batch['tiles'].to(device, non_blocking=True)
                gstate = batch['global_state'].to(device, non_blocking=True)
                actions = batch['actions'].to(device, non_blocking=True)
                act_mask = batch['action_mask'].to(device, non_blocking=True)
                labels = batch['labels'].to(device, non_blocking=True)
                r_deltas = batch['round_deltas'].to(device, non_blocking=True)

                with torch.autocast(device.type, dtype=amp_dt, enabled=(device.type == 'cuda')):
                    s_out = student(tiles, gstate, actions, act_mask, return_aux=True)
                    s_logits = s_out['policy_logits']
                    loss_ce = F.cross_entropy(s_logits, labels)
                    loss_val = F.smooth_l1_loss(s_out['delta_pred'], r_deltas)
                    if teacher is not None:
                        events = batch['events'].to(device, non_blocking=True)
                        ev_mask = batch['event_mask'].to(device, non_blocking=True)
                        with torch.inference_mode():
                            t_out = teacher(tiles, gstate, events, ev_mask, actions, act_mask)
                        loss_kd = masked_kd_kl_loss(s_logits, t_out['policy_logits'].float(), act_mask, temp=args.temp)
                        loss = args.kd_alpha * loss_kd + (1.0 - args.kd_alpha) * loss_ce + 0.05 * loss_val
                    else:
                        loss = loss_ce + 0.05 * loss_val

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                sched.step()

                global_step += 1
                loss_acc += float(loss.item()) * B
                hit_acc += int((s_logits.argmax(dim=-1) == labels).sum().item())
                samp_acc += B

            del ds, loader
            do_val = ((c_idx + 1) % args.val_every_chunks == 0) or (c_idx + 1 == num_chunks)
            val_metrics = evaluate_micro_val(student, teacher, val_loader, device, temp=args.temp) if do_val else None

            rec = {
                'epoch': epoch,
                'chunk': c_idx + 1,
                'num_chunks': num_chunks,
                'global_step': global_step,
                'elapsed_sec': round(time.perf_counter() - t0, 2),
                'train_loss': loss_acc / max(1, samp_acc),
                'train_top1': hit_acc / max(1, samp_acc),
                'val': val_metrics,
            }
            history.append(rec)
            save_micro_rollout_checkpoint(student, args.out / 'last.pt', step=global_step, metrics=rec)
            if val_metrics is not None:
                print(
                    f"[Epoch {epoch}/{args.epochs} chunk {c_idx+1}/{num_chunks} {rec['elapsed_sec']:.1f}s] "
                    f"train_top1={rec['train_top1']:.4f} val_ce={val_metrics['val_ce']:.4f} "
                    f"val_human_top1={val_metrics['val_human_top1']:.4f} "
                    f"val_teacher_agree={val_metrics['val_teacher_agree']:.4f}",
                    flush=True,
                )
                if val_metrics['val_ce'] < best_val_ce:
                    best_val_ce = val_metrics['val_ce']
                    save_micro_rollout_checkpoint(student, args.out / 'best.pt', step=global_step, metrics=rec)

            (args.out / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf8')
            torch.save({
                'model': student.state_dict(),
                'opt': opt.state_dict(),
                'sched': sched.state_dict(),
                'epoch': epoch,
                'next_chunk': c_idx + 1,
                'global_step': global_step,
                'best_val_ce': best_val_ce,
                'history': history,
            }, state_path)

    print(f'[MicroDistill] DONE. Best val_ce={best_val_ce:.4f} -> {args.out / "best.pt"}', flush=True)


if __name__ == '__main__':
    main()
