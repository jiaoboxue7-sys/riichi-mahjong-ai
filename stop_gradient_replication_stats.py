"""Paired crossed train-seed / evaluation-seed bootstrap, without baseline duplication."""
import json
from pathlib import Path

import numpy as np

from evaluate_ablation import aggregate
from replicate_stop_gradient import ROOT, GROUPS
from train_ablation import write_json

METRICS=('mean_rank','mean_score','mean_point_change','win_rate','deal_in_rate','last_rate')


def blocks(rows, seeds):
    ids=[(r['seed'],r['seat'],r['style']) for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate game identities')
    actual=sorted(set(r['seed'] for r in rows))
    if actual!=sorted(seeds):raise ValueError('Unmatched evaluation seeds')
    values=[]
    for seed in seeds:
        rr=[r for r in rows if r['seed']==seed]
        values.append([sum(r['rank'] for r in rr),sum(r['score'] for r in rr),
                       sum(r['rounds'] for r in rr),sum(r['wins'] for r in rr),
                       sum(r['deal_ins'] for r in rr),sum(r['rank']==4 for r in rr),len(rr)])
    return np.asarray(values,dtype=float),sorted(ids)


def estimates(sums):
    """sums (..., train, 7); macro-average rates across training seeds."""
    rank,score,rounds,wins,deals,last,n=np.moveaxis(sums,-1,0)
    return dict(mean_rank=(rank/n).mean(-1),mean_score=(score/n).mean(-1),
        mean_point_change=(score/n-25000).mean(-1),win_rate=(wins/rounds).mean(-1),
        deal_in_rate=(deals/rounds).mean(-1),last_rate=(last/n).mean(-1))


def crossed_summary(replicates, default, evaluation_seeds, repeats=10000, bootstrap_seed=20261031):
    """replicates[group] is a list of matched training-seed game-row lists.

    Same training and evaluation resamples apply to both groups. Evaluation
    seeds are crossed with training seeds, not independently redrawn per model.
    All four seats and selected styles stay together. Default is sampled only
    along its one actual evaluation axis and never gains fake training variance.
    """
    counts={len(v) for v in replicates.values()}
    if len(counts)!=1 or not counts or not next(iter(counts)):raise ValueError('Unmatched training replicates')
    train_n=next(iter(counts));matrices={};identities=None
    for group,rows_list in replicates.items():
        series=[]
        for rows in rows_list:
            a,ids=blocks(rows,evaluation_seeds)
            if identities is None:identities=ids
            elif ids!=identities:raise ValueError('Unmatched game identities')
            series.append(a)
        matrices[group]=np.asarray(series)
    base,ids=blocks(default,evaluation_seeds)
    if ids!=identities:raise ValueError('Unmatched baseline game identities')
    matrices['defensive']=base[None,...]
    rng=np.random.default_rng(bootstrap_seed)
    train_draw=rng.integers(train_n,size=(repeats,train_n))
    eval_draw=rng.integers(len(evaluation_seeds),size=(repeats,len(evaluation_seeds)))
    point={};samples={};reports={}
    for group,matrix in matrices.items():
        point[group]=estimates(matrix.sum(1))
        ti=np.zeros_like(train_draw[:,:1]) if group=='defensive' else train_draw
        sums=matrix[ti[:,:,None],eval_draw[:,None,:]].sum(2)
        samples[group]=estimates(sums)
        reports[group]={k:dict(estimate=float(point[group][k]),ci95=np.quantile(samples[group][k],[.025,.975]).tolist()) for k in METRICS}
    contrasts={}
    pairs=[('F1G0','F0G0'),('F1G0','defensive'),('F0G0','defensive')]
    for a,b in pairs:
        if a not in point or b not in point:continue
        contrasts[a+'-'+b]={k:dict(difference=float(point[a][k]-point[b][k]),
            ci95=np.quantile(samples[a][k]-samples[b][k],[.025,.975]).tolist()) for k in METRICS}
    return dict(groups=reports,contrasts=contrasts,training_seeds=train_n,evaluation_seeds=len(evaluation_seeds),
        bootstrap_repeats=repeats,training_seed_uncertainty_included=train_n>1,
        bootstrap_seed=bootstrap_seed,
        baseline_unique_games=len(default),baseline_training_replicates=0,
        method='paired crossed empirical bootstrap; percentile two-sided 95%; training-seed macro-average; no multiplicity correction')


def main():
    root=ROOT;prereg=json.loads((root/'preregistration.json').read_text(encoding='utf-8'))
    audit=json.loads((root/'match_audit.json').read_text(encoding='utf-8'))
    assert audit['completed'] and audit['unique_games']==3584
    rows={key:[e['row'] for e in audit['trace_audit'] if e['key']==key] for key in audit['signatures']}
    report=dict(completed=True,preregistration=prereg,unique_games=audit['unique_games'],
                scopes={},per_training_seed={},pooled_descriptive={},checkpoint_sha256={k:v['checkpoint_sha256'] for k,v in audit['signatures'].items()})
    for style in [*prereg['styles'],'combined']:
        selected={key:[r for r in rr if style=='combined' or r['style']==style] for key,rr in rows.items()}
        reps={g:[selected[f'{s}_{g}'] for s in prereg['training_seeds']] for g in GROUPS}
        report['scopes'][style]=crossed_summary(reps,selected['defensive'],prereg['evaluation_seeds'])
        report['per_training_seed'][style]={str(s):crossed_summary({g:[selected[f'{s}_{g}']] for g in GROUPS},
            selected['defensive'],prereg['evaluation_seeds']) for s in prereg['training_seeds']}
        report['pooled_descriptive'][style]={g:aggregate([r for seedrows in rr for r in seedrows]) for g,rr in reps.items()}
        report['pooled_descriptive'][style]['defensive']=aggregate(selected['defensive'])
        for stats in report['pooled_descriptive'][style].values():
            stats['mean_point_change']=stats['mean_score']-25000
    write_json(root/'comparison_report.json',report)
    print(json.dumps({style:r['contrasts'] for style,r in report['scopes'].items()},indent=2),flush=True)


if __name__=='__main__':main()
