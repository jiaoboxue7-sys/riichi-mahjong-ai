"""Public E6 gate and within-match credit assignment. No optimizer at inference."""
import copy
import numpy as np
import torch
from torch import nn
from torch.distributions import kl_divergence

from e1b_policy import E1BPolicy
from env_adapter import MatchAdapter
from v6_guarded_update import mean_policy_kl
from train_v6_rl import dist_for, ppo_objective
from v6_value_update import value_for


class TacticalPolicy(E1BPolicy):
    """A zero-initialized correction to the existing E5 gate, shared by live and replay."""
    def __init__(self, *args, tactical=False, **kw):
        super().__init__(*args, **kw)
        self.tactical = tactical
        self.situation = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.situation[-1].weight)
        nn.init.zeros_(self.situation[-1].bias)
        self.situation.requires_grad_(tactical)
        self.eval()

    def mix(self, state, context=None, equal=False, prior_only=False):
        original = super().mix(state, context, equal, prior_only)
        if not self.tactical or equal or prior_only:
            return original
        # Last 15 gate inputs = six hand features, nine objective statistics.
        hand = context[:, -15:-9]
        gap = (state[:, :1] - state[:, 1:4]) * 5
        ahead = torch.where(gap < 0, -gap, 4.).amin(1)
        behind = torch.where(gap > 0, gap, 4.).amin(1)
        threat = state[:, 5:8].sum(1)
        south = state[:, 13]
        lead = gap.amin(1).clamp(-3, 3)
        decision = torch.stack((lead, ahead.clamp_max(3), behind.clamp_max(3),
                                (gap < 0).sum(1)/3, south, state[:, 35]*south,
                                state[:, 36], threat, state[:, 8], threat*lead), 1)
        correction = self.situation(torch.cat((decision, hand), 1))
        return (original.clamp_min(1e-12).log() + correction / .5).softmax(1)


def round_ids(record):
    """Recover exact hand boundaries, including repeats and hands without choices."""
    game = MatchAdapter(record['seed'])
    seat = record['learner_seat']
    cursor, hand = 0, -1
    ids = []
    decisions = {d['step'] for d in record['learner_decisions'] if d['candidate_count'] > 1}
    for step, saved in enumerate(record['actions']):
        events = game.env.mjai_log
        hand += sum(event['type'] == 'start_kyoku' for event in events[cursor:])
        cursor = len(events)
        if step in decisions:
            if str(seat) not in saved or hand < 0:
                raise ValueError('Missing learner or round')
            ids.append(hand)
        game.step({p: next(i for i, c in enumerate(v.candidates) if c.key() == saved[str(p)])
                   for p, v in game.views().items()})
    if game.env.mjai_log != record['mjai_events'] or len(ids) != len(decisions):
        raise ValueError('Replay alignment failed')
    return np.asarray(ids, dtype=int)


def potentials(record, ends, terminal):
    starts = np.asarray(record['round_expected_reward'], dtype=float)
    ids = round_ids(record)
    if not len(ids) or len(ids) != len(ends) or not np.allclose(np.r_[starts[1:], terminal][ids], ends):
        raise ValueError('Round targets do not align with learner choices')
    return starts[ids]


def gae(phi, terminal, values, lam=.95):
    # Undiscounted rank objective. V predicts residual return = final utility - Phi.
    # At the last choice settle the full balance, even when later hands have no decisions.
    phi, values = np.asarray(phi, float), np.asarray(values, float)
    if phi.ndim != 1 or not len(phi) or values.shape != phi.shape or not 0 <= lam <= 1:
        raise ValueError('Invalid trajectory')
    rewards = np.diff(np.r_[phi, terminal])
    delta = rewards + np.diff(np.r_[values, 0.])
    out = np.empty_like(delta)
    carry = 0.
    for t in reversed(range(len(delta))):
        carry = delta[t] + lam * carry
        out[t] = carry
    if not np.isfinite(out).all() or not np.isclose(rewards.sum(), terminal-phi[0]):
        raise ValueError('Invalid credit')
    return out, terminal - phi


def credit_update(model, opt, critic, vopt, games, rng, device, batch=32, limit=.01):
    records, targets, spread = [], [], []
    for traj, terminal, phi in games:
        with torch.no_grad():
            values = value_for(critic, [x for x, _, _ in traj], device).cpu().numpy()
        advantages, returns = gae(phi, terminal, values)
        spread.append(float(advantages.std()))
        targets.extend(returns)
        records.extend((x, a, lp, adv, 1/len(traj))
                       for (x, a, lp), adv in zip(traj, advantages, strict=True))
    old = copy.deepcopy(model).requires_grad_(False)
    snapshot = copy.deepcopy(opt.state_dict())
    weights = np.array([r[4] for r in records])
    weights /= weights.mean()
    adv = np.array([r[3] for r in records])
    adv -= np.average(adv, weights=weights)
    adv /= max(np.sqrt(np.average(adv**2, weights=weights)), 1e-6)
    order = rng.permutation(len(records))
    losses = []
    for start in range(0, len(order), batch):
        ix = order[start:start+batch]
        rows = [records[i] for i in ix]
        states = [r[0] for r in rows]
        dist = dist_for(model, states, device)
        with torch.no_grad():
            previous = dist_for(old, states, device)
        actions = torch.tensor([r[1] for r in rows], device=device)
        logs = torch.tensor([r[2] for r in rows], device=device)
        if not torch.allclose(previous.log_prob(actions), logs, atol=2e-4, rtol=1e-4):
            raise ValueError('Behavior policy mismatch')
        w = torch.as_tensor(weights[ix], device=device, dtype=torch.float32)
        a = torch.as_tensor(adv[ix], device=device, dtype=torch.float32)
        loss, _ = ppo_objective(dist.log_prob(actions), logs, a, dist.entropy(), w)
        loss += .1 * (w * kl_divergence(previous, dist)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if len(losses)%8 == 0 and mean_policy_kl(old, model, records, device, batch) > limit:
            break
    kl = mean_policy_kl(old, model, records, device, batch)
    stats = dict(decisions=len(records), within_game_adv_std=float(np.mean(spread)),
                 loss_mean=float(np.mean(losses)), whole_rollout_kl=kl, rejected=kl > limit)
    if kl > limit:
        model.load_state_dict(old.state_dict())
        opt.load_state_dict(snapshot)
        return stats
    y = torch.tensor(np.asarray(targets), dtype=torch.float32, device=device)
    value_losses = []
    for start in range(0, len(order), batch):
        ix = order[start:start+batch]
        v = value_for(critic, [records[i][0] for i in ix], device)
        w = torch.as_tensor(weights[ix], device=device, dtype=torch.float32)
        loss = (w * (v-y[torch.as_tensor(ix, device=device)]).square()).mean()
        vopt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), .5, error_if_nonfinite=True)
        vopt.step()
        value_losses.append(float(loss.detach()))
    stats['critic_mse'] = float(np.mean(value_losses))
    return stats
