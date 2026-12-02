"""Conservative experimental PPO with whole-rollout KL audit and rollback."""
import copy
import numpy as np
import torch
from torch.distributions import kl_divergence

from train_v6_rl import dist_for, ppo_objective


def mean_policy_kl(old_model, model, records, device, batch_size):
    """Exact categorical KL averaged equally over games, on collected states."""
    total, weight = 0.0, 0.0
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            rows = records[start:start + batch_size]
            items = [r[0] for r in rows]
            old_dist = dist_for(old_model, items, device)
            new_dist = dist_for(model, items, device)
            values = kl_divergence(old_dist, new_dist)
            if not torch.isfinite(values).all(): raise RuntimeError('Nonfinite full categorical KL')
            w = torch.tensor([r[4] for r in rows], device=device)
            total += float((values * w).sum().item()); weight += float(w.sum().item())
    return total / weight


def guarded_update(model, optimizer, trajectories, device, batch_size, epochs, rng, target_kl):
    rewards = np.asarray([t[1] for t in trajectories], dtype=np.float64)
    centered = rewards - rewards.mean()
    records = [(x, a, lp, float(centered[g]), 1.0 / len(traj))
               for g, (traj, _) in enumerate(trajectories) if traj for x, a, lp in traj]
    if not records: raise ValueError('No learner decisions')
    old_model = copy.deepcopy(model).eval()
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    scale = max(float(np.std(rewards)), 1e-6)
    weights = np.asarray([r[4] for r in records]); weights /= weights.mean()
    losses = []; stop = False
    for _ in range(epochs):
        order = rng.permutation(len(records))
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]; batch = [records[i] for i in ids]
            dist = dist_for(model, [r[0] for r in batch], device)
            with torch.no_grad(): old_dist = dist_for(old_model, [r[0] for r in batch], device)
            actions = torch.tensor([r[1] for r in batch], device=device)
            old_logs = torch.tensor([r[2] for r in batch], device=device)
            adv = torch.tensor([r[3] / scale for r in batch], dtype=torch.float32, device=device)
            w = torch.tensor(weights[ids], dtype=torch.float32, device=device)
            loss, _ = ppo_objective(dist.log_prob(actions), old_logs, adv, dist.entropy(), w)
            categorical_kl = kl_divergence(old_dist, dist)
            if not torch.isfinite(categorical_kl).all(): raise RuntimeError('Nonfinite batch KL')
            # Modest penalty is relative to the policy that collected this update's data.
            loss = loss + 0.1 * (w * categorical_kl).mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step(); losses.append(float(loss.detach()))
            # Audit every 8 minibatches and again after the final minibatch.
            if len(losses) % 8 == 0:
                kl = mean_policy_kl(old_model, model, records, device, batch_size)
                if kl > target_kl:
                    stop = True; break
        if stop: break
    kl = mean_policy_kl(old_model, model, records, device, batch_size)
    if kl > target_kl:
        model.load_state_dict(old_model.state_dict(), strict=True)
        optimizer.load_state_dict(optimizer_before)
        return dict(decisions=len(records), loss_mean=float(np.mean(losses)),
                    whole_rollout_kl=kl, rejected=True, reason='whole-rollout KL exceeded limit; actor and optimizer restored')
    return dict(decisions=len(records), loss_mean=float(np.mean(losses)),
                whole_rollout_kl=kl, rejected=False)
