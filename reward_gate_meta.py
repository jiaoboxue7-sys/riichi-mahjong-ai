"""Differentiable building blocks for experimental reward gating.

This module is not a complete training driver. It deliberately does not start
or alter any existing experiment.
"""
import torch
from torch import nn


class RewardGate(nn.Module):
    def __init__(self, input_size, low=0.05, high=0.95):
        super().__init__()
        if not 0 <= low < high <= 1:
            raise ValueError('invalid gate bounds')
        self.low, self.high = low, high
        self.layers = nn.Sequential(nn.Linear(input_size, 32), nn.SiLU(),
                                    nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return self.low + (self.high - self.low) * self.layers(features).squeeze(-1).sigmoid()


def mixed_advantage(gate, features, terminal, predicted, baseline):
    alpha = gate(features)
    return (1 - alpha) * terminal + alpha * predicted - baseline


def differentiable_sgd(loss, named_parameters, learning_rate):
    """Compute a single functional SGD step with a retained higher-order graph."""
    parameters = dict(named_parameters)
    grads = torch.autograd.grad(loss, tuple(parameters.values()), create_graph=True)
    return {name: parameter - learning_rate * grad
            for (name, parameter), grad in zip(parameters.items(), grads, strict=True)}


def meta_gate_step(model, critic, gate, gate_optimizer, trajectories, device, rng,
                   inner_lr=0.0003, sample_per_game=8):
    """Experimental one-step meta update using disjoint games from one rollout.

    The outer objective is an action-level importance-ratio surrogate. It is
    not an unbiased full-trajectory off-policy correction.
    """
    import numpy as np
    from torch.distributions import Categorical
    from torch.func import functional_call
    from train_v6_rl import inputs
    from v6_policy import derive_actions, FEATURE_V1, FEATURE_V2
    from v6_value_update import value_for

    if len(trajectories) < 4 or len(trajectories) % 2:
        raise ValueError('Need an even number of at least four complete games')
    ordering = rng.permutation(len(trajectories))

    def batch(indices):
        records = []
        for index in indices:
            traj, final, ends = trajectories[int(index)]
            if not traj or len(traj) != len(ends):
                raise ValueError('Invalid trajectory')
            for j in rng.choice(len(traj), min(sample_per_game, len(traj)), replace=False):
                state, action, oldlog = traj[int(j)]
                records.append((state, action, oldlog, final, ends[int(j)]))
        states, actions, oldlogs, rewards, ends = zip(*records)
        tiles, globals_, raw, mask = inputs(states, device)
        upgraded, _ = derive_actions(raw, mask, source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        with torch.no_grad():
            values = value_for(critic, states, device)
        return (tiles, globals_, upgraded, mask), torch.as_tensor(actions, device=device), torch.as_tensor(oldlogs, dtype=torch.float32, device=device), torch.as_tensor(rewards, dtype=torch.float32, device=device), torch.as_tensor(ends, dtype=torch.float32, device=device), values

    inner = batch(ordering[:len(ordering)//2])
    outer = batch(ordering[len(ordering)//2:])
    selected = {n: p for n, p in model.named_parameters() if n.startswith('actor.')}
    if not selected:
        raise ValueError('Actor output parameters unavailable')

    def logprob(data, params=None):
        tensors, actions = data[0], data[1]
        output = model(*tensors) if params is None else functional_call(model, params, tensors, strict=False)
        return Categorical(logits=output[1].masked_fill(~tensors[3], -torch.inf)).log_prob(actions)

    adv = mixed_advantage(gate, inner[0][1], inner[3], inner[4], inner[5])
    loss = -((logprob(inner) - inner[2]).exp() * adv).mean()
    updated = differentiable_sgd(loss, selected, inner_lr)
    outer_ratio = (logprob(outer, updated) - outer[2]).exp().clamp(0.8, 1.2)
    outer_loss = -(outer_ratio * (outer[3] - outer[5])).mean()
    gate_optimizer.zero_grad(set_to_none=True)
    gradients = torch.autograd.grad(outer_loss, tuple(gate.parameters()))
    for parameter, grad in zip(gate.parameters(), gradients, strict=True):
        if not torch.isfinite(grad).all():
            raise RuntimeError('Nonfinite gate gradient')
        parameter.grad = grad
    norm = torch.nn.utils.clip_grad_norm_(gate.parameters(), 0.5, error_if_nonfinite=True)
    gate_optimizer.step()
    return {'outer_loss': float(outer_loss.detach()), 'gate_grad_norm': float(norm),
            'alpha_mean': float(gate(inner[0][1]).mean().detach())}
