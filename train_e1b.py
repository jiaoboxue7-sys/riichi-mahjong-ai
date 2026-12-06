"""E1-B: supervised immediate ron risk for discards, frozen E0 and E1."""
import argparse
from datetime import datetime
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from env_adapter import ROOT, MatchAdapter, Candidate
from e_outcomes import split
from e_policy import features, heads
from e_probe_data import CAL_FILES
from train_e import E1, TRACES, check_heads, provenance, pool, load, sha, atomic_json, save
from v6_public_context import encode_public
from v6_public_policy import collate_public, load_public_checkpoint

SEED = 4101
RANK_WEIGHT = 0.25


def risk_head(width):
    return nn.Sequential(nn.LayerNorm(width*4), nn.Linear(width*4, 128), nn.SiLU(), nn.Linear(128, 1))


@torch.no_grad()
def combined_logits(original, risk, bias, x, discard_mask):
    """Keep E1 for non-discards. Return safety logits, opposite to risk."""
    if discard_mask.dtype != torch.bool or discard_mask.shape != x.shape[:-1]:
        raise ValueError('Expected a boolean discard mask matching candidate dimensions')
    result = original(x).clone()
    result[...,1] = torch.where(discard_mask, -risk(x).squeeze(-1)-bias, result[...,1])
    return result


def labels(game, view, state, chosen):
    """Only return target data. No branch observations enter the actor features."""
    seat = view.player_id
    result = []
    for j, k in enumerate(state.indices):
        if view.candidates[k].kind != 'discard':
            continue
        if set(game.observations) != {seat}:
            raise ValueError('Expected single-actor discard')
        branch = game.env.clone()
        response = branch.step({seat:game.observations[seat].legal_actions()[k]})
        danger = any(Candidate.from_action(a).kind == 'ron'
                     for p, obs in response.items() if p != seat for a in obs.legal_actions())
        result.append((j, int(danger), view.candidates[k].key() != chosen))
    return result


@torch.no_grad()
def extract_game(path, seed, base):
    record = load(path)
    if not record['completed'] or record['seed'] != seed:
        raise ValueError(f'Wrong or incomplete trace: {path}')
    game = MatchAdapter(seed)
    seat = record['learner_seat']
    samples = []
    for saved in record['actions']:
        views = game.views()
        choices = {p: next(k for k,c in enumerate(v.candidates) if c.key() == saved[str(p)])
                   for p,v in views.items()}
        if seat in views:
            view = views[seat]
            state = encode_public(view)
            if len(state.indices) > 1:
                targets = labels(game, view, state, saved[str(seat)])
                if targets:
                    samples.append((state, targets))
        game.step(choices)
    if not samples or game.env.mjai_log != record['mjai_events']:
        raise ValueError(f'Replay mismatch or no discards: {path}')
    rows = []
    for start in range(0, len(samples), 32):
        states, targets = zip(*samples[start:start+32])
        _, x = features(base, collate_public(states))
        for k, target in enumerate(targets):
            ids, y, unseen = zip(*target)
            rows.append((x[k,list(ids)].clone(), torch.tensor(y,dtype=torch.float32), torch.tensor(unseen)))
    return rows


def batch(rows, device):
    x, y, unseen = zip(*rows)
    return (pad_sequence(x,batch_first=True).to(device),
            pad_sequence(y,batch_first=True,padding_value=-1).to(device),
            pad_sequence(unseen,batch_first=True).to(device))


def objective(z, y, weight):
    valid = y >= 0
    if z.shape != y.shape or not valid.any() or not ((y == -1)|(y == 0)|(y == 1)).all():
        raise ValueError('Expected binary risk with -1 padding')
    bce = F.binary_cross_entropy_with_logits(z[valid], y[valid], pos_weight=weight)
    pairs = (y[:,:,None] == 1) & (y[:,None,:] == 0)
    count = pairs.sum((1,2))
    cost = F.softplus(z[:,None,:]-z[:,:,None])
    rank = (cost*pairs).sum((1,2)) / count.clamp_min(1)
    return bce + RANK_WEIGHT * rank.sum() / (count>0).sum().clamp_min(1)


def offset(z, y):
    """Match average predicted risk to the independent calibration panel."""
    if not torch.isfinite(z).all() or not 0 < y.mean() < 1:
        raise ValueError('Calibration requires finite logits and both classes')
    lo, hi = -float(z.max())-40, -float(z.min())+40
    target = y.mean()
    for _ in range(50):
        mid = (lo+hi)/2
        if (z+mid).sigmoid().mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def metrics(prob, y, unseen):
    valid = y >= 0
    p, target = prob[valid], y[valid]
    if not torch.isfinite(p).all() or not len(p):
        raise ValueError('Invalid validation predictions')
    result = dict(candidates=len(p), dangerous=int(target.sum()), mean_risk=float(p.mean()),
                  brier=float((p-target).square().mean()))
    for name, mask in [('all',valid),('unchosen',valid & unseen)]:
        pair = ((y == 1)&mask)[:,:,None] & ((y == 0)&mask)[:,None,:]
        n = pair.sum((1,2))
        diff = prob[:,:,None] - prob[:,None,:]
        accuracy = (((diff>0).float()+.5*(diff==0))*pair).sum((1,2))/n.clamp_min(1)
        result[name] = dict(mixed=int((n>0).sum()), accuracy=float(accuracy[n>0].mean()) if n.any() else None)
    return result


def batches(files, shuffle=False):
    for path in files:
        rows = torch.load(path,map_location='cpu',weights_only=True)
        if shuffle:
            rows = [rows[i] for i in torch.randperm(len(rows)).tolist()]
        for j in range(0,len(rows),128):
            yield rows[j:j+128]


@torch.no_grad()
def predict(model, files, device, original=False):
    parts = []
    for rows in batches(files):
        x,y,u = batch(rows,device)
        z = -model(x)[...,1] if original else model(x).squeeze(-1)
        parts.extend((a[b>=0], b[b>=0], c[b>=0]) for a,b,c in zip(z.cpu(),y.cpu(),u.cpu()))
    return batch(parts,'cpu')


def train(base, original, meta):
    train_ids, val_ids = split()
    out = ROOT/'rl_runs'/('e1b_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print(out,flush=True)
    atomic_json(out/'manifest.json',dict(parent=meta, e1=sha(E1/'best.pt'), script=sha(__file__),
                target='immediate_legal_ron', seed=SEED, epochs=3, lr=.0003, rank_weight=RANK_WEIGHT,
                pos_weight='sqrt(train negatives / positives)', train=train_ids, validation=val_ids))
    groups = {}
    total = positive = 0
    for name, indices, paths, seed in [('train',train_ids,TRACES,2520000000),
            ('validation',val_ids,TRACES,2520000000),('calibration',range(len(CAL_FILES)),CAL_FILES,2510000000)]:
        groups[name] = []
        for start in range(0,len(indices),8):
            rows = []
            for i in indices[start:start+8]:
                rows.extend(extract_game(paths[i],seed+i,base))
            if name == 'train':
                y = torch.cat([r[1] for r in rows])
                total += len(y)
                positive += int(y.sum())
            path = out/f'{name}_{start:04d}.pt'
            save(path,rows)
            groups[name].append(path)
            print(name,min(start+8,len(indices)),len(indices),flush=True)
    if not 0 < positive < total:
        raise ValueError('Training requires both risk classes')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    weight = torch.tensor(math.sqrt((total-positive)/positive),device=device)
    torch.manual_seed(SEED)
    model = risk_head(base.width).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0003)
    old,y,u = predict(original,groups['validation'],'cpu',True)
    reference = metrics(old.sigmoid(),y,u)
    history = []
    best = -1
    for epoch in range(1,4):
        order = torch.randperm(len(groups['train'])).tolist()
        model.train()
        for rows in batches([groups['train'][i] for i in order],True):
            x,y,_ = batch(rows,device)
            loss = objective(model(x).squeeze(-1),y,weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        model.eval()
        z,y,_ = predict(model,groups['calibration'],device)
        bias = offset(z[y>=0],y[y>=0])
        z,y,u = predict(model,groups['validation'],device)
        row = metrics((z+bias).sigmoid(),y,u)
        row.update(epoch=epoch,offset=bias,raw_brier=metrics(z.sigmoid(),y,u)['brier'])
        if row['all']['accuracy'] is None:
            raise ValueError('No mixed validation states')
        if row['all']['accuracy'] > best:
            best = row['all']['accuracy']
            save(out/'best.pt',dict(risk=model.state_dict(),offset=bias,metrics=row,
                                    width=base.width,e1=sha(E1/'best.pt'),target='immediate_legal_ron'))
        history.append(row)
        atomic_json(out/'history.json',dict(reference=reference,positive=positive,total=total,epochs=history))
        print(row,flush=True)
    atomic_json(out/'complete.json',dict(best_sha256=sha(out/'best.pt'),epochs=len(history)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['check','train'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    meta = provenance()
    ck = check_heads(meta)
    base,_ = load_public_checkpoint(pool.BASE)
    base.eval().requires_grad_(False)
    original = heads(base.width).eval().requires_grad_(False)
    original.load_state_dict(ck['heads'])
    if args.stage == 'check':
        i = split()[1][0]
        rows = extract_game(TRACES[i],2520000000+i,base)
        x,y,u = batch(rows,'cpu')
        print('E1 verified. Validation replay',i,metrics((-original(x)[...,1]).sigmoid(),y,u))
        return
    train(base,original,meta)


if __name__ == '__main__':
    main()
