"""Read-only, decision-weighted gate and Adam diagnostics for the D2 study."""
import numpy as np
import torch

from v6_public_context import GLOBAL_SIZE


def gate_stats(trajectories, alphas):
    """Summarize applied weights in trajectory order, separating ties for first.

    The public encoding has relative seats only. Unlike the match evaluator,
    it cannot resolve ties by absolute player ID, so leading is strict.
    East/South filter by round wind. Score groups include extension rounds.
    """
    values = np.asarray(alphas, dtype=np.float64)
    states = [state.global_state for traj, _, _ in trajectories for state, _, _ in traj]
    if not states or values.shape != (len(states),):
        raise ValueError('Expected one gate weight per decision in a nonempty batch')
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Gate weights must be finite and in [0, 1]')
    features = np.stack(states)
    if features.shape != (len(states), GLOBAL_SIZE) or not np.isfinite(features).all():
        raise ValueError('Invalid public global features')
    # full_policy.encode stores actor first, all scores divided by 50,000.
    # v6_public_context.encode_public appends the extra features after this prefix.
    winds = features[:, 12:16]
    if not np.all((winds == 0) | (winds == 1)) or not np.all(winds.sum(axis=1) == 1):
        raise ValueError('Expected a one-hot public round wind')
    own, best_other = features[:, 0], features[:, 1:4].max(axis=1)
    groups = dict(east=winds[:, 0] == 1, south=winds[:, 1] == 1,
                  leading=own > best_other, chasing=own < best_other, tied=own == best_other)
    p05, p95 = np.percentile(values, [5, 95])
    result = dict(alpha_count=len(states), alpha_mean=float(values.mean()),
                  alpha_min=float(values.min()), alpha_max=float(values.max()),
                  alpha_std=float(values.std()), alpha_p05=float(p05), alpha_p95=float(p95))
    for name, mask in groups.items():
        selected = values[mask]
        result[f'alpha_{name}_count'] = len(selected)
        result[f'alpha_{name}'] = float(selected.mean()) if selected.size else None
    return result


@torch.no_grad()
def optimizer_stats(gate, optimizer):
    """Return bias-corrected sqrt(v_hat) statistics after an ordinary Adam step."""
    groups = {id(p): group for group in optimizer.param_groups for p in group['params']}
    result = {}
    for name, param in gate.named_parameters():
        group = groups.get(id(param))
        state = optimizer.state.get(param)
        if group is None or not state or 'exp_avg_sq' not in state:
            raise ValueError(f'Missing Adam state for {name}')
        step = int(state['step'])
        if step < 1:
            raise ValueError(f'Invalid Adam step for {name}')
        beta2, eps = group['betas'][1], float(group['eps'])
        moment = state['max_exp_avg_sq' if group.get('amsgrad') else 'exp_avg_sq']
        rms = (moment.detach().cpu().double() / (1 - beta2**step)).sqrt().numpy()
        if not np.isfinite(rms).all():
            raise ValueError(f'Invalid Adam second moment for {name}')
        result[name] = dict(step=step, eps=eps, rms_median=float(np.median(rms)),
                            rms_max=float(rms.max()), below_eps_fraction=float((rms < eps).mean()))
    return result
