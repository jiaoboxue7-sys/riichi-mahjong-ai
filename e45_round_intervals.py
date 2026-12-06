"""Paired seed bootstrap for per-round rates, resampling within opponent table."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent/'diagnostics/e45_frozen_u10_v1'
report=json.loads((root/'report.json').read_text())
games=report['games']
seeds=report['config']['seeds']
assert len(games)==512 and len(seeds)==128
rng=np.random.default_rng(29471)
values=[]
for table in report['config']['tables']:
    groups={}
    for game in games:
        if game['table']==table:
            groups.setdefault(game['seed'],[]).append(game)
    assert len(groups)==32 and all(len(g)==4 for g in groups.values())
    blocks=np.array([[[sum(g['players'][arm][k] for g in rows) for k in ('rounds','wins','deal_ins')]
                       for arm in ('candidate','parent')] for rows in groups.values()])
    values.append(blocks[rng.integers(32,size=(20000,32))].sum(1))
totals=sum(values)
rates=totals[:,:,1:]/totals[:,:,:1]
intervals=np.quantile(rates[:,0]-rates[:,1],[.025,.975],axis=0)
out=dict(zip(['win_delta_ci95','deal_in_delta_ci95'],intervals.T.tolist()))
out['bootstrap']='20000 per-table paired seed resamples; pooled round counts; E5 minus E4'
(root/'round_intervals.json').write_text(json.dumps(out,indent=2))
print(out,report['summary']['overall'],report['summary']['candidate_minus_parent'],report['stats'])
for table,row in report['summary']['by_table'].items():
    print(table,row['candidate']['mean_rank'],row['parent']['mean_rank'])
