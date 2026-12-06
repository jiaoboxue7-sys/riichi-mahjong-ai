"""E1 frozen V6 features from logged actions, grouped by complete half-game."""
import json
import numpy as np
import torch
from torch.nn import functional as F

from env_adapter import MatchAdapter
from play_match import match_result
from train_v6_rl import inputs
from v6_public_context import encode_public
from e_policy import features, heads


def outcomes(events, seat, rank):
    if rank not in (1, 2, 3, 4) or seat not in range(4):
        raise ValueError('Invalid seat or terminal rank')
    rows = []
    active = False
    for event in events:
        kind = event['type']
        if kind == 'start_kyoku':
            if active:
                raise ValueError('Missing end_kyoku')
            active, win, safe = True, False, True
        elif kind == 'hora':
            if not active:
                raise ValueError('Win outside round')
            win |= event['actor'] == seat
            safe &= not (event['target'] == seat and event['actor'] != seat)
        elif kind == 'end_kyoku':
            if not active:
                raise ValueError('Unmatched end_kyoku')
            rows.append((float(win), float(safe), (4-rank)/3))
            active = False
    if active or not rows:
        raise ValueError('Incomplete game')
    return rows


def examples(record):
    seat, result = record['learner_seat'], record['result']
    labels = outcomes(record['mjai_events'], seat, result['ranks'][seat])
    if not record['completed'] or len(labels) != result['rounds']:
        raise ValueError('Incomplete trace')
    game = MatchAdapter(record['seed'])
    samples = []
    cursor, hand = 0, -1
    for saved in record['actions']:
        events = game.env.mjai_log
        hand += sum(e['type'] == 'start_kyoku' for e in events[cursor:])
        cursor = len(events)
        views = game.views()
        choices = {}
        for pid, view in views.items():
            index = next((i for i, c in enumerate(view.candidates) if c.key() == saved[str(pid)]), None)
            if index is None:
                raise ValueError('Logged action unavailable')
            choices[pid] = index
            if pid == seat:
                state = encode_public(view)
                if len(state.indices) > 1:
                    if not 0 <= hand < len(labels):
                        raise ValueError('Round alignment failed')
                    selected = next((j for j, k in enumerate(state.indices)
                                     if view.candidates[k].key() == saved[str(pid)]), None)
                    if selected is None:
                        raise ValueError('Chosen action absent from deduplicated candidates')
                    samples.append((state, selected, labels[hand]))
        game.step(choices)
    if not samples or match_result(game) != result or game.env.mjai_log != record['mjai_events']:
        raise ValueError('Replay result or events differ')
    return samples


@torch.no_grad()
def extract(base, record, device):
    samples = examples(record)
    rows = []
    for i in range(0, len(samples), 32):
        states, actions, _ = zip(*samples[i:i+32])
        _, feats = features(base, inputs(states, device))
        rows.append(feats[torch.arange(len(states)), list(actions)].cpu())
    return torch.cat(rows), torch.tensor([s[2] for s in samples])


def split():
    # Within every five consecutive training updates reserve one whole update.
    rng = np.random.default_rng(4101)
    val = {block*5+int(rng.integers(5)) for block in range(8)}
    return [i for i in range(640) if i//16 not in val], [i for i in range(640) if i//16 in val]


def fit(base, traces, device, save_epoch, cache, save):
    train, valid = split()
    data = {}
    for i, path in enumerate(traces):
        file = cache/f'{i:04d}.pt'
        if file.exists():
            data[i] = torch.load(file, map_location='cpu', weights_only=True)
        else:
            record = json.loads(path.read_text(encoding='utf8'))
            if record['seed'] != 2520000000+i:
                raise ValueError(f'Unexpected training seed in {path}')
            data[i] = extract(base, record, device)
            save(file, data[i])
        if (i+1) % 16 == 0:
            print(f'E1 replay {i+1}/640', flush=True)
    def combine(ids):
        return tuple(torch.cat(parts) for parts in zip(*(data[i] for i in ids)))
    x, y = combine(train)
    vx, vy = combine(valid)
    del data
    model = heads(base.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    baseline = ((vy-y.mean(0))**2).mean(0)
    best = float('inf')
    for epoch in range(1, 4):
        model.train()
        for ids in torch.randperm(len(x)).split(512):
            loss = F.binary_cross_entropy_with_logits(model(x[ids].to(device)), y[ids].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            model.eval()
            pred = torch.cat([model(b.to(device)).sigmoid().cpu() for b in vx.split(512)])
            mse = ((pred-vy)**2).mean(0)
            if not torch.isfinite(mse).all():
                raise ValueError('Invalid validation metrics')
            score = float((mse / baseline.clamp_min(1e-8)).mean())
            report = dict(epoch=epoch, train_rows=len(x), validation_rows=len(vx), mse=mse.tolist(),
                          constant_mse=baseline.tolist(), relative_mse=score)
            print(report, flush=True)
            save_epoch(model, report, score < best)
            best = min(score, best)
