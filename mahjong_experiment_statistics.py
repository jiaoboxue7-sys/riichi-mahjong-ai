"""Configurable paired crossed bootstrap, including direct style heterogeneity."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from danger_calibration import sha
from evaluate_ablation import aggregate
from stop_gradient_replication_stats import METRICS,blocks,estimates
from strategy_followup_training import ROOT,read,validate
from train_ablation import write_json


def interval(values,confidence):
    tail=(1-confidence)/2
    return np.quantile(values,[tail,1-tail]).tolist()


def sampled_estimates(matrix,training_indices,evaluation_indices,chunk_size=1000):
    """Slice only the replicate axis: identical draws, bounded peak memory."""
    values={k:np.empty(len(evaluation_indices)) for k in METRICS}
    for start in range(0,len(evaluation_indices),chunk_size):
        end=min(start+chunk_size,len(evaluation_indices))
        sums=matrix[training_indices[start:end,:,None],evaluation_indices[start:end,None,:]].sum(2)
        for key,array in estimates(sums).items():values[key][start:end]=array
    return values


def analyze(rows,p,repeats=None):
    n=len(p['training_seeds']);seeds=p['evaluation_seeds'];repeats=repeats or p['bootstrap_repeats']
    rng=np.random.default_rng(p['bootstrap_seed'])
    td=rng.integers(n,size=(repeats,n));sd=rng.integers(len(seeds),size=(repeats,len(seeds)))
    fixed=np.broadcast_to(np.arange(n),(repeats,n))
    groups=[*p['groups'],'defensive'];pairs=[(a,b) for a,b in combinations(p['groups'][::-1],2)]
    pairs += [(g,'defensive') for g in p['groups']]
    points={};samples={};conditional={};result={};per_seed={};descriptive={}
    for scope in [*p['styles'],'combined']:
        rr={k:[r for r in v if scope=='combined' or r['style']==scope] for k,v in rows.items()}
        matrices={};identities=None
        for group in groups:
            selected=[rr['defensive']] if group=='defensive' else [rr[f'{s}_{group}'] for s in p['training_seeds']]
            a=[]
            for records in selected:
                matrix,ids=blocks(records,seeds)
                if identities is None:identities=ids
                elif ids!=identities:raise ValueError('Unmatched model/seat/style/seed identities')
                a.append(matrix)
            matrices[group]=np.array(a)
        points[scope]={};samples[scope]={};conditional[scope]={};est={};contrasts={};per_seed[scope]={}
        descriptive[scope]={}
        for group,matrix in matrices.items():
            point=estimates(matrix.sum(1));points[scope][group]=point
            ti=np.zeros_like(td[:,:1]) if group=='defensive' else td
            fi=np.zeros_like(fixed[:,:1]) if group=='defensive' else fixed
            sample=sampled_estimates(matrix,ti,sd)
            cond=sampled_estimates(matrix,fi,sd)
            samples[scope][group]=sample;conditional[scope][group]=cond
            est[group]={k:dict(estimate=float(point[k]),ci95=interval(sample[k],.95),
                ci975=interval(sample[k],.975),fixed_training_models_eval_only_ci95=interval(cond[k],.95)) for k in METRICS}
            allrows=rr['defensive'] if group=='defensive' else [r for s in p['training_seeds'] for r in rr[f'{s}_{group}']]
            descriptive[scope][group]=aggregate(allrows)
            for i,seed in enumerate(p['training_seeds'] if group!='defensive' else ['fixed_default']):
                per_seed[scope].setdefault(str(seed),{})[group]={k:float(v) for k,v in estimates(matrix[i:i+1].sum(1)).items()}
        for a,b in pairs:
            contrasts[a+'-'+b]={k:dict(difference=float(points[scope][a][k]-points[scope][b][k]),
                ci95=interval(samples[scope][a][k]-samples[scope][b][k],.95),
                ci975=interval(samples[scope][a][k]-samples[scope][b][k],.975),
                fixed_training_models_eval_only_ci95=interval(conditional[scope][a][k]-conditional[scope][b][k],.95)) for k in METRICS}
        result[scope]=dict(groups=est,contrasts=contrasts)
    # Direct interaction-style comparison, not 'one significant and the other not'.
    heterogeneity={}
    if 'F1G1' in p['groups'] and 'cautious' in p['styles']:
        other=[s for s in p['styles'] if s!='cautious']
        for key in METRICS:
            observed=points['cautious']['F1G1'][key]-points['cautious']['F1G0'][key]
            observed-=np.mean([points[s]['F1G1'][key]-points[s]['F1G0'][key] for s in other])
            sampled=samples['cautious']['F1G1'][key]-samples['cautious']['F1G0'][key]
            sampled-=np.mean([samples[s]['F1G1'][key]-samples[s]['F1G0'][key] for s in other],axis=0)
            heterogeneity[key]=dict(difference=float(observed),ci95=interval(sampled,.95),
                exploratory=True,definition='(G1-G0 at F1, cautious) minus equal mean of the other three styles; all axes paired')
    primary=[]
    for spec in p['primary']:
        d=result[spec['scope']]['contrasts'][spec['a']+'-'+spec['b']][spec['metric']]
        ci=interval(samples[spec['scope']][spec['a']][spec['metric']]-samples[spec['scope']][spec['b']][spec['metric']],spec['confidence'])
        lower=spec.get('favorable_direction','lower' if spec['metric'] in ('mean_rank','deal_in_rate','last_rate') else 'higher')=='lower'
        favorable=(ci[1]<0 if lower else ci[0]>0)
        unfavorable=(ci[0]>0 if lower else ci[1]<0)
        decision='favorable_conditional_evidence' if favorable else 'unfavorable_evidence' if unfavorable else 'inconclusive_fixed_budget_stop'
        primary.append(dict(**spec,difference=d['difference'],interval=ci,decision=decision))
    return dict(completed=True,scopes=result,primary=primary,style_heterogeneity=heterogeneity,
        per_training_seed=per_seed,pooled_descriptive=descriptive,bootstrap_repeats=repeats,
        training_seed_uncertainty_included=True,eval_only_intervals_are_conditional_not_primary=True,
        independent_training_seeds=n,evaluation_seed_blocks=len(seeds),fixed_default_reused_not_independently_duplicated=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--directory',type=Path,default=ROOT)
    ap.add_argument('--cohort',required=True);a=ap.parse_args();validate(a.directory)
    folder=a.directory/a.cohort;p=read(folder/'preregistration.json');audit=read(folder/'match_audit.json')
    assert audit['completed'] and audit['unique_formal_records']==p['expected_games']
    rows={k:[e['row'] for e in audit['trace_audit'] if e['key']==k] for k in audit['signatures']}
    report=analyze(rows,p)
    report.update(preregistration_sha256=sha(folder/'preregistration.json'),
        statistics_source_sha256=sha(__file__),formal_records=audit['unique_formal_records'],
        checkpoint_sha256={k:s['checkpoint_sha256'] for k,s in audit['signatures'].items()})
    write_json(folder/'comparison_report.json',report)
    print(a.cohort,report['primary'],flush=True)


if __name__=='__main__':main()
