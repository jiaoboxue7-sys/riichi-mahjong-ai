"""D2 gate ablations. The frozen D implementation remains unchanged."""
import math

import torch
from torch import nn
from torch.distributions import Categorical
from torch.func import functional_call

from reward_gate_meta import RewardGate, differentiable_sgd, mixed_advantage
from reward_gate_meta import meta_gate_step as original_step
from train_v6_rl import inputs
from v6_policy import FEATURE_V1, FEATURE_V2, derive_actions
from v6_value_update import value_for


def make_gate(size, random_output, init_seed):
    """Consume the same global RNG draws as D, even when randomizing the head."""
    gate = RewardGate(size)
    if random_output:
        weight = gate.layers[-1].weight
        generator = torch.Generator(device=weight.device).manual_seed(init_seed)
        nn.init.normal_(weight, mean=0., std=.02, generator=generator)
    return gate


def _sample(trajectories, indices, limit, critic, device, rng):
    records = []
    for index in indices:
        traj, final, ends = trajectories[int(index)]
        if not traj or len(traj) != len(ends):
            raise ValueError('Invalid trajectory')
        count = min(limit, len(traj))
        for j in rng.choice(len(traj), count, replace=False):
            state, action, oldlog = traj[int(j)]
            records.append((state, action, oldlog, final, ends[int(j)], 1. / count))
    states, actions, oldlogs, rewards, ends, weights = zip(*records)
    tiles, features, raw, mask = inputs(states, device)
    upgraded, _ = derive_actions(raw, mask, source_schema=FEATURE_V1, target_schema=FEATURE_V2)
    with torch.no_grad():
        values = value_for(critic, states, device)
    tensors = tiles, features, upgraded, mask
    data = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in (oldlogs, rewards, ends, weights)]
    return tensors, torch.as_tensor(actions, device=device), *data, values


def _standardize(advantages, weights):
    # Normalize per-decision weights to sum to one. Each sampled game has equal mass.
    weights = weights / weights.sum()
    centered = advantages - (weights * advantages).sum()
    variance = (weights * centered.square()).sum()
    # Clamp before sqrt to keep its derivative finite even for constant returns.
    return centered / variance.clamp_min(1e-12).sqrt(), weights


def _logprob(model, tensors, actions, params=None):
    output = model(*tensors) if params is None else functional_call(model, params, tensors, strict=False)
    return Categorical(logits=output[1].masked_fill(~tensors[3], -torch.inf)).log_prob(actions)


def _normalized_step(model, critic, gate, gate_optimizer, trajectories, device, rng, inner_lr, limit):
    if len(trajectories) < 4 or len(trajectories) % 2:
        raise ValueError('Need an even number of at least four complete games')
    order = rng.permutation(len(trajectories))
    half = len(order) // 2
    inner = _sample(trajectories, order[:half], limit, critic, device, rng)
    outer = _sample(trajectories, order[half:], limit, critic, device, rng)
    selected = {n: p for n, p in model.named_parameters() if n.startswith('actor.')}
    if not selected:
        raise ValueError('Actor output parameters unavailable')

    tensors, actions, oldlog, final, ends, weights, values = inner
    features = tensors[1]
    adv = mixed_advantage(gate, features, final, ends, values)
    normalized, mass = _standardize(adv, weights)
    ratio = (_logprob(model, tensors, actions) - oldlog).exp()
    updated = differentiable_sgd(-(mass * ratio * normalized).sum(), selected, inner_lr)

    # Keep D's outer action-level surrogate unchanged for a single-factor comparison.
    tensors, actions, oldlog, final, _, _, values = outer
    outer_ratio = (_logprob(model, tensors, actions, updated) - oldlog).exp().clamp(.8, 1.2)
    outer_loss = -(outer_ratio * (final - values)).mean()
    gate_optimizer.zero_grad(set_to_none=True)
    gradients = torch.autograd.grad(outer_loss, tuple(gate.parameters()))
    for parameter, grad in zip(gate.parameters(), gradients, strict=True):
        parameter.grad = grad
    norm = nn.utils.clip_grad_norm_(gate.parameters(), .5, error_if_nonfinite=True)
    gate_optimizer.step()
    with torch.no_grad():
        return dict(outer_loss=float(outer_loss), gate_grad_norm=float(norm),
                    alpha_mean=float(gate(features).mean()))


def meta_gate_step(model, critic, gate, gate_optimizer, trajectories, device, rng,
                   inner_lr=.0003, sample_per_game=8, normalize=False):
    """Optionally standardize the inner advantage. Layer norms are post-clipping."""
    if not math.isfinite(inner_lr) or inner_lr <= 0 or sample_per_game < 1:
        raise ValueError('Expected positive inner_lr and sample_per_game')
    step = _normalized_step if normalize else original_step
    metrics = step(model, critic, gate, gate_optimizer, trajectories, device, rng, inner_lr, sample_per_game)
    metrics['layer_grad_norms'] = {
        name: float(torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in gate.layers[i].parameters()])))
        for name, i in [('hidden1', 0), ('hidden2', 2), ('output', 4)]
    }
    return metrics
