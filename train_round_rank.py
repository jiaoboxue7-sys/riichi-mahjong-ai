"""Estimate final placement for the V6 seat from public start-of-hand information."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
RUNS = ('v6_value_trial80', 'v6_value_next80', 'v6_value_stage3_160', 'v6_value_stage4_400')
BENCH = ROOT / 'diagnostics/v6_value_stage4_eval256'
REWARD = np.array([1., 1/3, -1/3, -1.])
FEATURES = ['score_rel_' + str(i) for i in range(4)] + ['gap_rel_' + str(i) for i in (1, 2, 3)] + [
    'dealer_rel', 'initial_seat', 'current_rank', 'wind', 'kyoku', 'honba', 'kyotaku']


def boundary(event, seat):
    scores = event['scores']
    order = sorted(range(4), key=lambda p: (-scores[p], p))
    rank = order.index(seat)
    wind = 'ESWN'.index(event['bakaze'])
    relative = [scores[(seat+i) % 4] for i in range(4)]
    features = [(s-25000)/10000 for s in relative]
    features += [(relative[0]-s)/10000 for s in relative[1:]]
    features += [((event['oya']-seat) % 4)/3, seat/3, rank/3, wind/3,
                 (event['kyoku']-1)/3, event['honba']/5, event['kyotaku']/5]
    # All tied at the opening is its own baseline bucket.
    bucket = wind*5 + (0 if len(set(scores)) == 1 else rank+1)
    return features, bucket


def read_game(path, seat=None, expected=None):
    record = json.loads(path.read_text(encoding='utf8'))
    if seat is None:
        seat = record['learner_seat']
    final = record['result']
    events = [e for e in record['mjai_events'] if e['type'] == 'start_kyoku']
    if not record['completed'] or not events or len(events) != final['rounds'] or sorted(final['ranks']) != [1,2,3,4]:
        raise ValueError(f'Incomplete match: {path}')
    rank = final['ranks'][seat]
    if expected and (record['seed'],rank,len(events)) != expected:
        raise ValueError(f'Test report mismatch: {path}')
    return record['seed'], seat, rank-1, [boundary(e, seat) for e in events]


def datasets(seed):
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for name in RUNS:
        paths = sorted((ROOT/'rl_runs'/name/'traces').glob('game_*.json'))
        if len(paths) < 2:
            raise ValueError(f'Missing training corpus: {name}')
        order = rng.permutation(len(paths))
        for pos, idx in enumerate(order):
            (val if pos < len(paths)//5 else train).append(read_game(paths[idx]))
    report = json.loads((BENCH/'report.json').read_text(encoding='utf8'))
    for g in report['games']:
        s, p = g['seed'], g['seat']
        test.append(read_game(BENCH/f'v6_{s}_{p}.json', p, (s,g['rank'],g['rounds'])))
    groups = [{g[0] for g in split} for split in (train,val,test)]
    if any(groups[i] & groups[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('A seed crosses partitions')
    if len(test) != 256 or len({(s,p) for s,p,_,_ in test}) != 256 or len(groups[2]) != 64:
        raise ValueError('Expected 64 complete seat rotations')
    return train,val,test


def arrays(games):
    rows = [(x, b, rank, seed) for seed, _, rank, hands in games for x,b in hands]
    x,b,y,s = zip(*rows)
    return torch.tensor(x,dtype=torch.float32), np.array(b), torch.tensor(y), np.array(s)


def predictor():
    return nn.Sequential(nn.Linear(len(FEATURES),48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,4))


def quality(probs, y):
    obs = np.eye(4)[y]
    err = probs @ REWARD - REWARD[y]
    return dict(n=len(y),reward_mse=float((err**2).mean()), reward_bias=float(err.mean()),
                brier=float(((probs-obs)**2).sum(1).mean()),
                log_loss=float(-np.log(probs[np.arange(len(y)),y].clip(1e-12)).mean()),
                predicted_rank_pct=(100*probs.mean(0)).round(2).tolist(),
                observed_rank_pct=(100*obs.mean(0)).round(2).tolist())


def evaluate(probs, table, buckets, y, seeds):
    baseline = table[buckets]
    result = {}
    for label, take in [('all',np.ones(len(y),bool)),('south',buckets//5==1),
                        ('south_first',buckets==6),('south_fourth',buckets==9)]:
        if not take.any():
            continue
        result[label] = {key:quality(p[take],y[take]) for key,p in [('model',probs),('table',baseline)]}
        delta = ((probs[take]@REWARD-REWARD[y[take]])**2 -
                 (baseline[take]@REWARD-REWARD[y[take]])**2)
        # Keep all four seats and all hands together when resampling seeds.
        blocks = np.array([(delta[seeds[take]==s].sum(),(seeds[take]==s).sum()) for s in np.unique(seeds)])
        totals = blocks[np.random.default_rng(31).integers(len(blocks),size=(5000,len(blocks)))].sum(1)
        valid = totals[:,1]>0
        result[label]['mse_delta_ci95'] = np.quantile(totals[valid,0]/totals[valid,1],[.025,.975]).tolist()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'rl_runs/round_rank_v1')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--check-data',action='store_true')
    args=parser.parse_args()
    if args.epochs<1: parser.error('epochs must be positive')
    torch.set_num_threads(1)
    torch.manual_seed(42)
    splits=datasets(42)
    (xt,bt,yt,_),(xv,_,yv,_),(xe,be,ye,se)=map(arrays,splits)
    sizes={k:{'matches':len(g),'hands':len(x)} for k,g,x in zip(('train','validation','test'),splits,(xt,xv,xe))}
    print(json.dumps(sizes),flush=True)
    table=np.ones((20,4))
    np.add.at(table,(bt,yt.numpy()),1)
    table/=table.sum(1,keepdims=True)
    model=predictor()
    if args.check_data:
        with torch.inference_mode():
            assert model(xe[:4]).shape==(4,4)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    checkpoint=args.output/'best.pt'
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    loss_fn=nn.CrossEntropyLoss()
    best=float('inf')
    for epoch in range(1,args.epochs+1):
        model.train()
        for ids in torch.randperm(len(xt)).split(128):
            loss=loss_fn(model(xt[ids]),yt[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            val=loss_fn(model(xv),yv).item()
        if val<best:
            best=val
            torch.save(dict(state_dict=model.state_dict(),epoch=epoch,features=FEATURES),checkpoint)
        if epoch==1 or epoch%5==0: print(f'epoch={epoch} validation_log_loss={val:.4f}',flush=True)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(saved['state_dict'])
    with torch.inference_mode():
        probs=model(xe).softmax(1).numpy().astype(float)
    metrics=evaluate(probs,table,be,ye.numpy(),se)
    report=dict(splits=sizes,split_seed=42,best_epoch=saved['epoch'],validation_log_loss=best,
                test_source=str(BENCH),reward=REWARD.tolist(),unit='equal weight per hand',metrics=metrics)
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    for label,group in metrics.items():
        print(f"{label}: hands={group['model']['n']} MSE model={group['model']['reward_mse']:.4f} table={group['table']['reward_mse']:.4f} delta95={group['mse_delta_ci95']}")
    print(args.output/'report.json')


if __name__=='__main__':
    main()
