"""Summarize E1 validation decisions with paired half-game bootstrap intervals."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from train_e import E1, load, sha, check_heads, provenance
from e_outcomes import split


def auc(y,p):
    order = np.argsort(p)
    a = p[order]
    ranks = (np.searchsorted(a,a,'left')+np.searchsorted(a,a,'right')+1)/2
    n = y.sum()
    if n==0 or n==len(y):
        return None
    return float((ranks[y[order]==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def summarize(folder):
    ck = check_heads(provenance())
    train,valid = split()
    games = [load(folder/f'{i:04d}.json') for i in valid]
    if [g['game'] for g in games]!=valid:
        raise ValueError('Validation split mismatch')
    baseline = 1-float(torch.cat([torch.load(E1/'features'/f'{i:04d}.pt',weights_only=True,map_location='cpu')[1][:,1] for i in train]).mean())
    rng = np.random.default_rng(4101)
    draws = rng.integers(len(games),size=(5000,len(games)))
    def estimate(groups):
        a = np.array([(sum(v),len(v)) for v in groups],float)
        if not a[:,1].sum():
            return None
        z = a[draws].sum(1)
        return [float(a[:,0].sum()/a[:,1].sum()),*np.quantile(z[z[:,1]>0,0]/z[z[:,1]>0,1],[.025,.975]).tolist()]
    rows = [r for g in games for r in g['rows']]
    y,p = (np.array([r[k] for r in rows]) for k in ('deal','p'))
    mse = float(np.mean((p-y)**2))
    if abs(mse-ck['metrics']['mse'][1])>1e-6:
        raise ValueError('Cannot reproduce validation MSE')
    result = dict(games=len(games),rounds=sum(g['rounds'] for g in games),deal_rounds=sum(g['deals'] for g in games),
                  decisions=len(rows),positive=int(y.sum()),mean_risk=float(p.mean()),baseline=baseline,mse=mse,auc=auc(y,p),
                  mse_gain=estimate([[(baseline-r['deal'])**2-(r['p']-r['deal'])**2 for r in g['rows']] for g in games]),
                  checkpoint=sha(E1/'best.pt'),interval='estimate and paired 95% percentile CI, resample 128 half-games 5000 times')
    selected = [(r['risk'][str(r['chosen'])][0],r['deal'],r['p']) for r in rows if str(r['chosen']) in r['risk']]
    immediate,final,prob = np.array(selected).T
    result['chosen_discard'] = dict(n=len(selected),immediate=int(immediate.sum()),eventual=int(final.sum()),
                                    both=int((immediate*final).sum()),auc=auc(immediate,prob))
    for name in ('all','riichi','no_riichi','unchosen'):
        groups = []
        for g in games:
            group = []
            for r in g['rows']:
                if name in ('riichi','no_riichi') and r['threat'] != (name=='riichi'):
                    continue
                cards = [z for j,z in r['risk'].items() if name!='unchosen' or int(j)!=r['chosen']]
                if len(cards)<2:
                    continue
                danger,gen,risk,logit = np.array(cards).T
                bad,good = risk[danger==1],risk[danger==0]
                pair = None
                if len(bad) and len(good):
                    diff = bad[:,None]-good
                    pair = float((diff>0).mean()+.5*(diff==0).mean())
                group.append(dict(n=len(cards),bad=int(danger.sum()),pair=pair,
                                  head=danger[risk.argmin()],v6=danger[logit.argmax()],random=danger.mean(),
                                  gen=float(risk[gen==1].mean()-risk[gen==0].mean()) if gen.min()!=gen.max() else None))
            groups.append(group)
        flat = [r for group in groups for r in group]
        stats = dict(states=len(flat),candidates=sum(r['n'] for r in flat),dangerous=sum(r['bad'] for r in flat),
                     mixed=sum(r['pair'] is not None for r in flat),gen_states=sum(r['gen'] is not None for r in flat))
        for k in ('pair','gen','head','v6','random'):
            stats[k] = estimate([[r[k] for r in group if r[k] is not None] for group in groups])
        stats['head_minus_v6'] = estimate([[r['head']-r['v6'] for r in group] for group in groups])
        result[name] = stats
    (folder/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(result,allow_nan=False))


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
