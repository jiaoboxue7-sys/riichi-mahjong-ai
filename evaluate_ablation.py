"""Old eight development seeds, identical four opponent pools, exact replays."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from ablation_policy import AblationAgent, SPECS
from defensive_policy import DefensiveAgent
from env_adapter import ENGINE_VERSION, RULE_FLAGS
from event_policy import EventAgent
from match_agents import BaselineAgent
from play_match import run_match, replay_match
from style_opponents import CautiousAgent, CallingAgent
from train_ablation import write_json

SEEDS = list(range(71000,71008))
STYLES = ['speed','cautious','calling','frozen_neural']
CODE = ('evaluate_ablation.py','ablation_policy.py','event_policy.py','defensive_policy.py',
        'full_policy.py','match_agents.py','style_opponents.py','env_adapter.py','play_match.py')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace_statistics(record, seat):
    r = record['result']
    row = dict(seed=record['seed'],seat=seat,rounds=r['rounds'],wins=r['wins'][seat],
        deal_ins=r['deal_in_rounds'][seat],rank=r['ranks'][seat],score=r['scores'][seat],
        riichi_rounds=0,post_riichi_deal_in_rounds=0,deal_in_payments=[],win_receipts=[],round_point_changes=[])
    start_score = None; reached = False; dealt_after_reach = False
    for e in record['mjai_events']:
        if e['type'] == 'start_kyoku':
            if start_score is not None: row['round_point_changes'].append(e['scores'][seat]-start_score)
            start_score=e['scores'][seat]; reached=False; dealt_after_reach=False
        elif e['type'] == 'reach_accepted' and e['actor'] == seat:
            reached=True; row['riichi_rounds']+=1
        elif e['type'] == 'hora':
            if e['actor']==seat: row['win_receipts'].append(e['deltas'][seat])
            if e['target']==seat and e['actor']!=seat:
                row['deal_in_payments'].append(-e['deltas'][seat])
                dealt_after_reach |= reached
        elif e['type']=='end_kyoku':
            row['post_riichi_deal_in_rounds']+=int(dealt_after_reach)
    if start_score is not None: row['round_point_changes'].append(r['scores'][seat]-start_score)
    if len(row['round_point_changes']) != row['rounds'] or sum(row['round_point_changes']) != row['score']-25000:
        raise AssertionError('Round payout accounting')
    return row


def distribution(values):
    return (dict(n=len(values),mean=float(np.mean(values)),
                 quantiles={str(q):float(np.quantile(values,q)) for q in (0,.1,.25,.5,.75,.9,1)})
            if values else dict(n=0,mean=None,quantiles={}))


def aggregate(rows):
    rounds=sum(r['rounds'] for r in rows)
    reaches=sum(r['riichi_rounds'] for r in rows)
    return dict(matches=len(rows),rounds=rounds,wins=sum(r['wins'] for r in rows),
        win_rate=sum(r['wins'] for r in rows)/rounds,
        deal_in_rate=sum(r['deal_ins'] for r in rows)/rounds,
        mean_rank=float(np.mean([r['rank'] for r in rows])),mean_score=float(np.mean([r['score'] for r in rows])),
        first_rate=float(np.mean([r['rank']==1 for r in rows])),last_rate=float(np.mean([r['rank']==4 for r in rows])),
        riichi_rounds=reaches,post_riichi_deal_in_rounds=sum(r['post_riichi_deal_in_rounds'] for r in rows),
        post_riichi_deal_in_rate=sum(r['post_riichi_deal_in_rounds'] for r in rows)/reaches if reaches else None,
        deal_in_payment_distribution=distribution([x for r in rows for x in r['deal_in_payments']]),
        round_point_change_distribution=distribution([x for r in rows for x in r['round_point_changes']]),
        win_receipt_distribution=distribution([x for r in rows for x in r['win_receipts']]),matches_detail=rows)


def paired(a,b,key):
    # One seed block includes all of that seed's seats and opponent pools.
    ids=np.random.default_rng(17).integers(0,len(SEEDS),(5000,len(SEEDS)))
    def values(report):
        rows=report['matches_detail']
        if key in ('win_rate','deal_in_rate'):
            numerator='wins' if key=='win_rate' else 'deal_ins'
            return np.asarray([[sum(r[numerator] for r in rows if r['seed']==s),
                                sum(r['rounds'] for r in rows if r['seed']==s)] for s in SEEDS])
        field='rank' if key=='mean_rank' else 'score'
        return np.asarray([np.mean([r[field] for r in rows if r['seed']==s]) for s in SEEDS])
    x,y=values(a),values(b)
    if x.ndim==2:
        xx,yy=x[ids].sum(1),y[ids].sum(1); diff=xx[:,0]/xx[:,1]-yy[:,0]/yy[:,1]
    else: diff=(x-y)[ids].mean(1)
    return dict(difference=a[key]-b[key],seed_cluster_95_interval=np.quantile(diff,[.025,.975]).tolist(),
                independent_seed_clusters=8,bootstrap_repeats=5000)


def comparisons(groups, pairs):
    report={}
    for a,b in pairs:
        if a in groups and b in groups:
            report[a+'-'+b]={key:paired(groups[a],groups[b],key)
                             for key in ('mean_rank','mean_score','win_rate','deal_in_rate')}
    return report


def validate_old_cache():
    report=json.loads(Path('event_results/match_report.json').read_text(encoding='utf-8'))
    sig=report['signature']
    if sig['seeds']!=SEEDS or sig['styles']!=STYLES or sig['engine']!=ENGINE_VERSION or sig['rules']!=RULE_FLAGS:
        raise ValueError('Old evaluation configuration differs')
    if sig['baseline_sha256']!=sha('defensive_results/best.pth') or report['new_sha256']!=sha('event_results/best.pth'):
        raise ValueError('Reference checkpoint changed')
    for name,digest in sig['code_sha256'].items():
        if sha(name)!=digest: raise ValueError('Old evaluation source changed: '+name)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('ablation_results'))
    parser.add_argument('--groups',nargs='+',choices=['baseline','C-old',*SPECS],default=['baseline','C-old',*SPECS])
    args=parser.parse_args();torch.set_num_threads(2)
    root=args.directory; config=json.loads((root/'config.json').read_text(encoding='utf-8'))
    oldreport=validate_old_cache()
    frozen=DefensiveAgent(checkpoint='defensive_results/best.pth')
    reportpath=root/'match_report.json'
    report=json.loads(reportpath.read_text(encoding='utf-8')) if reportpath.exists() else dict(groups={})
    pairs=config['matched_pairs']+[[n,'baseline'] for n in SPECS]+[['C','C-old']]
    for name in args.groups:
        checkpoint=Path('defensive_results/best.pth' if name=='baseline' else
                        'event_results/best.pth' if name=='C-old' else root/name/'last.pth')
        signature=dict(checkpoint_sha256=sha(checkpoint),baseline_sha256=sha('defensive_results/best.pth'),
            historical_event_sha256=sha('event_results/best.pth'),engine=ENGINE_VERSION,rules=RULE_FLAGS,
            seeds=SEEDS,styles=STYLES,seats=[0,1,2,3],code_sha256={n:sha(n) for n in CODE})
        folder=root/'match_traces'/name; folder.mkdir(parents=True,exist_ok=True)
        signaturepath=folder/'signature.json'
        if signaturepath.exists() and json.loads(signaturepath.read_text(encoding='utf-8'))!=signature:
            raise ValueError('Cached ablation games have a different signature')
        write_json(signaturepath,signature)
        if name not in ('baseline','C-old'):
            agent=AblationAgent(checkpoint=checkpoint)
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if saved['epoch']!=config['epochs'] or saved['seed']!=config['seed'] or not saved['trained']:
                raise ValueError('Use matched final epoch checkpoint only')
        else: agent=frozen if name=='baseline' else EventAgent(checkpoint=checkpoint)
        group=dict(signature=signature,styles={}); started=time.perf_counter(); verified=[]
        for style in STYLES:
            rows=[]
            for seed in SEEDS:
                for seat in range(4):
                    path=folder/style/f'seed{seed}_seat{seat}.json'
                    if name in ('baseline','C-old'):
                        source=Path('event_results/match_traces')/style/('current' if name=='baseline' else 'new')/path.name
                    else: source=path
                    if source.exists(): record=json.loads(source.read_text(encoding='utf-8'))
                    else:
                        opponents={p:(BaselineAgent() if style=='speed' else CautiousAgent() if style=='cautious'
                                      else CallingAgent() if style=='calling' else frozen) for p in range(4)}
                        opponents[seat]=agent; record=run_match(seed,opponents,path)
                    if record['seed']!=seed: raise AssertionError('Trace seed mismatch')
                    replay_match(source)
                    verified.append(dict(path=str(source),sha256=sha(source)))
                    rows.append(dict(style=style,**trace_statistics(record,seat)))
                print(f'{name} {style} seed={seed} complete/replayed',flush=True)
            group['styles'][style]=aggregate(rows)
            write_json(root/name/'partial_match_report.json',group)
        group['combined']=aggregate([row for style in STYLES for row in group['styles'][style]['matches_detail']])
        group['exact_replays_verified']=len(verified); group['trace_audit']=verified
        group['elapsed_seconds']=time.perf_counter()-started
        if name in ('baseline','C-old'):
            key='current' if name=='baseline' else 'new'
            for style in STYLES:
                for metric in ('mean_rank','mean_score','win_rate','deal_in_rate'):
                    if abs(group['styles'][style][metric]-oldreport['styles'][style][key][metric])>1e-12:
                        raise AssertionError('Reused reference metrics differ')
        report['groups'][name]=group
        report['comparisons']={style:comparisons({n:g['styles'][style] for n,g in report['groups'].items()},pairs)
                               for style in STYLES}
        report['comparisons']['combined']=comparisons({n:g['combined'] for n,g in report['groups'].items()},pairs)
        report['exact_replays_verified']=sum(g['exact_replays_verified'] for g in report['groups'].values())
        report['scope']='one training seed; reused 8 development seeds; no calibration or RL; exploratory paired CIs, no multiplicity claim'
        report['completed']=set(report['groups'])=={'baseline','C-old',*config['variants']}
        write_json(reportpath,report)
        print('GROUP COMPLETE',name,json.dumps({k:v for k,v in group['combined'].items()
             if k not in ('matches_detail','deal_in_payment_distribution','round_point_change_distribution','win_receipt_distribution')}),flush=True)


if __name__=='__main__':main()
