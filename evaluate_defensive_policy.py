"""Predeclared same-opponent/seed/seat hanchan comparisons, no test selection."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from defensive_policy import DefensiveAgent
from env_adapter import ENGINE_VERSION, RULE_FLAGS
from evaluate_full_policy import paired_interval
from full_policy import FullPolicyAgent
from play_match import replay_match
from riichienv import calculate_shanten
from train_full_policy import evaluate


class ProbeAgent:
    def __init__(self,agent):
        self.agent=agent
        self.counts=Counter()

    def choose(self,v):
        chosen=self.agent.choose(v)
        threats=[p for p in range(4) if p!=v.player_id and v.riichi_declared[p]]
        disc=[(i,c) for i,c in enumerate(v.candidates) if c.kind=='discard']
        if threats and disc and not v.riichi_declared[v.player_id]:
            minimum=min(calculate_shanten([t for t in v.hand if t!=c.tile]) for _,c in disc)
            safe=lambda c: all(c.tile//4 in {t//4 for t in v.discards[p]} for p in threats)
            if minimum>=2 and any(safe(c) for _,c in disc):
                self.counts['weak_hand_with_all_threat_genbutsu']+=1
                if v.candidates[chosen].kind=='discard' and not safe(v.candidates[chosen]):
                    self.counts['unsafe_push_despite_genbutsu']+=1
        return chosen


def bootstrap(a,b,key):
    seeds=sorted({x['seed'] for x in a['matches_detail']})
    av=np.array([np.mean([r[key] for r in a['matches_detail'] if r['seed']==s]) for s in seeds])
    bv=np.array([np.mean([r[key] for r in b['matches_detail'] if r['seed']==s]) for s in seeds])
    ids=np.random.default_rng(17).integers(0,len(seeds),(5000,len(seeds)))
    return dict(difference=float((av-bv).mean()),seed_cluster_95_interval=np.quantile((av-bv)[ids].mean(1),[.025,.975]).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-only',action='store_true')
    p.add_argument('--directory',type=Path,default=Path('defensive_results'))
    args=p.parse_args()
    args.directory.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    cohorts={'same_conditions':list(range(60000,60008)),
             'fresh_confirmation':list(range(62000,62016))}
    baseline=Path('tenhou_imitation_results/best.pth')
    signature=dict(engine=ENGINE_VERSION,rules=RULE_FLAGS,cohorts=cohorts,
        baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        code_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in
            ('evaluate_defensive_policy.py','env_adapter.py','match_agents.py','play_match.py')})
    cachepath=args.directory/'baseline_matches.json'
    cache=json.loads(cachepath.read_text()) if cachepath.exists() else {}
    if cache.get('signature')!=signature:
        cache=dict(signature=signature)
    report=dict(signature=signature)
    total_replays=0
    for cohort,seeds in cohorts.items():
        report[cohort]={}
        for name,agent in [('current',FullPolicyAgent(checkpoint=baseline))]+([] if args.baseline_only else
                [('enhanced',DefensiveAgent(checkpoint=args.directory/'best.pth'))]):
            traces=args.directory/'match_traces'/cohort/name
            if name=='current' and cohort in cache:
                result=cache[cohort]
            else:
                wrapped=ProbeAgent(agent)
                result=evaluate(None,seeds,traces,wrapped)
                result['defense_probe']=dict(wrapped.counts)
                # Auxiliary payout statistics include honba/pots as in events.
                payouts=[]; losses=[]
                for row in result['matches_detail']:
                    rec=json.loads((traces/f'seed{row["seed"]}_seat{row["seat"]}.json').read_text())
                    for e in rec['mjai_events']:
                        if e['type']=='hora' and e['actor']==row['seat']:
                            payouts.append(e['deltas'][row['seat']])
                        if e['type']=='hora' and e['target']==row['seat'] and e['actor']!=row['seat']:
                            losses.append(-e['deltas'][row['seat']])
                result['mean_hora_receipt_including_pots']=float(np.mean(payouts)) if payouts else None
                result['mean_deal_in_payment']=float(np.mean(losses)) if losses else None
                result['first_rate']=np.mean([r['rank']==1 for r in result['matches_detail']]).item()
                result['last_rate']=np.mean([r['rank']==4 for r in result['matches_detail']]).item()
                if name=='current':
                    cache[cohort]=result
                    cachepath.write_text(json.dumps(cache,indent=2),encoding='utf-8')
            report[cohort][name]=result
            print(cohort,name,json.dumps({k:v for k,v in result.items() if k!='matches_detail'}),flush=True)
            if not args.baseline_only:
                for seed in seeds:
                    for seat in range(4):
                        replay_match(traces/f'seed{seed}_seat{seat}.json')
                        total_replays+=1
        if not args.baseline_only:
            a,b=report[cohort]['enhanced'],report[cohort]['current']
            report[cohort]['comparison']=dict(win_rate=paired_interval(a,b),
                rank=bootstrap(a,b,'rank'),score=bootstrap(a,b,'score'))
            # Deal-in proportion also clusters by seed, preserving denominators.
            aa={**a,'wins':sum(r['deal_ins'] for r in a['matches_detail']),
                'win_rate':a['deal_in_rate'],'matches_detail':[{**r,'wins':r['deal_ins']} for r in a['matches_detail']]}
            bb={**b,'wins':sum(r['deal_ins'] for r in b['matches_detail']),
                'win_rate':b['deal_in_rate'],'matches_detail':[{**r,'wins':r['deal_ins']} for r in b['matches_detail']]}
            report[cohort]['comparison']['deal_in_rate']=paired_interval(aa,bb)
    if not args.baseline_only:
        report['enhanced_sha256']=hashlib.sha256((args.directory/'best.pth').read_bytes()).hexdigest()
        report['exact_replays_verified']=total_replays
        (args.directory/'match_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
