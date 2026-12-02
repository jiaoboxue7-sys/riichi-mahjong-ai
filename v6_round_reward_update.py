"""Public-information value baseline for the guarded PPO experiment."""
import copy
import numpy as np
import torch
from torch import nn
from torch.distributions import kl_divergence

from train_v6_rl import dist_for, ppo_objective
from v6_guarded_update import mean_policy_kl
from v6_public_policy import collate_public


from v6_value_update import value_for


def value_update(model, optimizer, value_model, value_optimizer, trajectories, device, batch_size, rng, target_kl):
    records = [(x, a, lp, float(reward), 1.0 / len(traj), end)
               for traj, reward, ends in trajectories if traj
               for (x, a, lp), end in zip(traj, ends, strict=True)]
    if not records:
        raise ValueError('No learner decisions')
    weights = np.asarray([r[4] for r in records], dtype=np.float64)
    weights /= weights.mean()
    values = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            values.extend(value_for(value_model, [r[0] for r in records[start:start + batch_size]], device).cpu().tolist())
    returns = np.asarray([r[3] for r in records], dtype=np.float64)
    # Local advantage: (end - start) - (V(state) - start) = end - V(state).
    # Mix with the original Monte Carlo advantage to retain actual outcomes.
    ends = np.asarray([r[5] for r in records], dtype=np.float64)
    advantages = 0.5 * (returns + ends) - np.asarray(values)
    if not np.isfinite(advantages).all():
        raise RuntimeError('Nonfinite value prediction')
    # Normalize with the same per-game weights used by PPO.
    mean = float(np.average(advantages, weights=weights))
    std = float(np.sqrt(np.average((advantages - mean) ** 2, weights=weights)))
    advantages = (advantages - mean) / max(std, 1e-6)
    old_model = copy.deepcopy(model).eval()
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    losses = []
    order = rng.permutation(len(records))
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = [records[i] for i in ids]
        dist = dist_for(model, [r[0] for r in batch], device)
        with torch.no_grad():
            old_dist = dist_for(old_model, [r[0] for r in batch], device)
        actions = torch.tensor([r[1] for r in batch], device=device)
        old_logs = torch.tensor([r[2] for r in batch], device=device)
        adv = torch.tensor(advantages[ids], dtype=torch.float32, device=device)
        w = torch.tensor(weights[ids], dtype=torch.float32, device=device)
        loss, _ = ppo_objective(dist.log_prob(actions), old_logs, adv, dist.entropy(), w)
        loss = loss + .1 * (w * kl_divergence(old_dist, dist)).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite policy loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if len(losses) % 8 == 0 and mean_policy_kl(old_model, model, records, device, batch_size) > target_kl:
            break
    kl = mean_policy_kl(old_model, model, records, device, batch_size)
    if kl > target_kl:
        model.load_state_dict(old_model.state_dict(), strict=True)
        optimizer.load_state_dict(optimizer_before)
        return dict(decisions=len(records), loss_mean=float(np.mean(losses)), whole_rollout_kl=kl,
                    rejected=True, reason='KL exceeded limit; actor restored; value update skipped')
    value_losses = []
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = [records[i] for i in ids]
        prediction = value_for(value_model, [r[0] for r in batch], device)
        target = torch.tensor(returns[ids], dtype=torch.float32, device=device)
        w = torch.tensor(weights[ids], dtype=torch.float32, device=device)
        loss = (w * (prediction - target).square()).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite value loss')
        value_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(value_model.parameters(), .5, error_if_nonfinite=True)
        value_optimizer.step()
        value_losses.append(float(loss.detach()))
    return dict(decisions=len(records), loss_mean=float(np.mean(losses)), whole_rollout_kl=kl,
                rejected=False, value_loss_mean=float(np.mean(value_losses)),
                value_mse_before=float(np.average((returns - np.asarray(values)) ** 2, weights=weights)),
                value_mean=float(np.average(values, weights=weights)), advantage_std_before=std)
