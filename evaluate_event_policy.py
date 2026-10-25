"""Frozen predeclared new seeds, four distinct opponent pools, identical seats."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from defensive_policy import DefensiveAgent
from event_policy import EventAgent
from env_adapter import ENGINE_VERSION,RULE_FLAGS
from evaluate_full_policy import paired_interval
from evaluate_defensive_policy import bootstrap
from match_agents import BaselineAgent
from play_match import run_match,replay_match
from style_opponents import CautiousAgent,CallingAgent


def evaluate(agent,style,seeds,directory,frozen):
    rows=[]
    for seed in seeds:
        for seat in range(4):
            opponents={p: (BaselineAgent() if style=='speed' else CautiousAgent() if style=='cautious'
                else CallingAgent() if style=='calling' else frozen) for p in range(4)}
            opponents[seat]=agent
            path=directory/f'seed{seed}_seat{seat}.json'
            r=run_match(seed,opponents,path)['result']
            rows.append(dict(seed=seed,seat=seat,rounds=r['rounds'],wins=r['wins'][seat],
                deal_ins=r['deal_in_rounds'][seat],rank=r['ranks'][seat],score=r['scores'][seat]))
        print(f'{style}: completed seed {seed}',flush=True)
    rounds=sum(r['rounds'] for r in rows)
    return dict(matches=len(rows),rounds=rounds,wins=sum(r['wins'] for r in rows),
        win_rate=sum(r['wins'] for r in rows)/rounds,deal_in_rate=sum(r['deal_ins'] for r in rows)/rounds,
        mean_rank=float(np.mean([r['rank'] for r in rows])),mean_score=float(np.mean([r['score'] for r in rows])),
        first_rate=float(np.mean([r['rank']==1 for r in rows])),last_rate=float(np.mean([r['rank']==4 for r in rows])),matches_detail=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline-only',action='store_true')
    args=p.parse_args();torch.set_num_threads(2)
    root=Path('event_results');root.mkdir(exist_ok=True)
    baseline=Path('defensive_results/best.pth');seeds=list(range(71000,71008))
    styles=['speed','cautious','calling','frozen_neural']
    signature=dict(engine=ENGINE_VERSION,rules=RULE_FLAGS,seeds=seeds,styles=styles,
        baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        code_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in
            ('evaluate_event_policy.py','style_opponents.py','env_adapter.py','play_match.py','defensive_policy.py')})
    cachepath=root/'baseline_matches.json';cache=json.loads(cachepath.read_text()) if cachepath.exists() else {}
    if cache.get('signature')!=signature:cache=dict(signature=signature)
    report=dict(signature=signature,styles={})
    old=DefensiveAgent(checkpoint=baseline)
    new=None if args.baseline_only else EventAgent(checkpoint=root/'best.pth')
    verified=0
    for style in styles:
        if style not in cache:
            cache[style]=evaluate(old,style,seeds,root/'match_traces'/style/'current',old)
            cachepath.write_text(json.dumps(cache,indent=2),encoding='utf-8')
        report['styles'][style]=dict(current=cache[style])
        print('current',style,json.dumps({k:v for k,v in cache[style].items() if k!='matches_detail'}),flush=True)
        if new is not None:
            r=evaluate(new,style,seeds,root/'match_traces'/style/'new',old)
            report['styles'][style]['new']=r
            report['styles'][style]['comparison']=dict(win_rate=paired_interval(r,cache[style]),
                rank=bootstrap(r,cache[style],'rank'),score=bootstrap(r,cache[style],'score'))
            for name in ('current','new'):
                for seed in seeds:
                    for seat in range(4):
                        replay_match(root/'match_traces'/style/name/f'seed{seed}_seat{seat}.json');verified+=1
            (root/'partial_match_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if new is not None:
        report['exact_replays_verified']=verified
        report['new_sha256']=hashlib.sha256((root/'best.pth').read_bytes()).hexdigest()
        (root/'match_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
