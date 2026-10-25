"""Replay existing prefixes and inspect frozen policies on identical public views."""
from collections import Counter
import json
from pathlib import Path

import torch
from env_adapter import MatchAdapter
from full_policy import FullPolicyAgent
from riichienv import calculate_shanten
from riichienv.convert import tid_to_mjai
from analyze_v5_opponent_reversal import ROOT, RUNS

OUT=ROOT/'diagnostics/v5_opponent_reversal_20261023/detailed'


def choose_recorded(views,batch):
    choices={}
    if set(map(int,batch))!=set(views):raise ValueError('Replay active-player mismatch')
    for pid,view in views.items():
        indices=[i for i,c in enumerate(view.candidates) if c.key()==batch[str(pid)]]
        if not indices:raise ValueError('Recorded action unavailable')
        choices[pid]=indices[0]
    return choices


def action_info(view,index,winner=None):
    c=view.candidates[index]
    result=dict(kind=c.kind,tile=tid_to_mjai(c.tile) if c.tile is not None else None,
                consumed=[tid_to_mjai(t) for t in c.consume_tiles])
    if c.kind=='discard':
        after=list(view.hand);after.remove(c.tile)
        result['shanten_after']=int(calculate_shanten(after))
        threats=[p for p in range(4) if p!=view.player_id and view.riichi_declared[p]]
        result['genbutsu_all_riichi']=bool(threats) and all(c.tile//4 in {t//4 for t in view.discards[p]} for p in threats)
        if winner is not None:
            result['genbutsu_to_actual_winner']=c.tile//4 in {t//4 for t in view.discards[winner]}
    return result


def first_divergences():
    output={}
    for cohort,folder in RUNS.items():
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        examples=[];counts=Counter()
        for seed in report['manifest']['seeds']:
            for seat in range(4):
                records={arm:json.loads((folder/'traces'/arm/f'seed{seed}_seat{seat}.json').read_text(encoding='utf-8')) for arm in ('v5','v4_B')}
                a,b=records['v5']['actions'],records['v4_B']['actions']
                step=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
                if step is None:
                    if len(a)!=len(b):raise ValueError('Identical prefix with unequal match lengths')
                    counts['identical_matches']+=1;continue
                adapter=MatchAdapter(seed)
                for batch in a[:step]:adapter.step(choose_recorded(adapter.views(),batch))
                views=adapter.views()
                ca,cb=choose_recorded(views,a[step]),choose_recorded(views,b[step])
                changed=[p for p in views if ca[p]!=cb[p]]
                if changed!=[seat]:raise ValueError(f'Unexpected first divergence players: {changed}')
                x,y=action_info(views[seat],ca[seat]),action_info(views[seat],cb[seat])
                counts[f'{y["kind"]} -> {x["kind"]}']+=1
                examples.append(dict(seed=seed,seat=seat,step=step,v4_B=y,v5=x,
                    final_rank_v4=records['v4_B']['result']['ranks'][seat],final_rank_v5=records['v5']['result']['ranks'][seat]))
        output[cohort]=dict(counts=dict(counts),examples=examples)
        print('first divergences',cohort,dict(counts),flush=True)
    (OUT/'first_divergences.json').write_text(json.dumps(output,indent=2),encoding='utf-8')


def inspect_case(case,agents):
    record=json.loads(Path(case['path']).read_text(encoding='utf-8'));seat=case['seat']
    target=max(i for i,e in enumerate(record['mjai_events'][:case['event']]) if e['type']=='dahai' and e['actor']==seat)
    adapter=MatchAdapter(case['seed'])
    for step,batch in enumerate(record['actions']):
        before=len(adapter.env.mjai_log);views=adapter.views();choices=choose_recorded(views,batch)
        adapter.step(choices)
        after=len(adapter.env.mjai_log)
        if before<=target<after:
            if adapter.env.mjai_log!=record['mjai_events'][:after]:raise ValueError('Prefix replay log mismatch')
            view=views[seat]
            discards=[i for i,c in enumerate(view.candidates) if c.kind=='discard']
            winner=case['winner']
            selected={a:action_info(view,agent.choose(view),winner) for a,agent in agents.items()}
            options=[action_info(view,i,winner) for i in discards]
            return dict(**case,step=step,discard_event=target,
                actual=action_info(view,choices[seat],winner),same_view_choices=selected,
                hand=[tid_to_mjai(t) for t in view.hand],riichi_declared=list(view.riichi_declared),
                own_melds=[[tid_to_mjai(t) for t in m] for m in view.melds[seat]],
                best_shanten_after=min((x['shanten_after'] for x in options),default=None),
                safe_to_winner_options=[x for x in options if x.get('genbutsu_to_actual_winner')],
                safe_to_all_riichi_options=[x for x in options if x.get('genbutsu_all_riichi')])
    raise ValueError('Target discard never reached')


def main():
    torch.set_num_threads(1)
    report=json.loads((RUNS['defensive']/'report.json').read_text(encoding='utf-8'))
    agents={arm:FullPolicyAgent(checkpoint=report['manifest']['checkpoints'][arm]['path']) for arm in ('v4_B','v5')}
    for agent in agents.values():agent.model.requires_grad_(False)
    first_divergences()
    cases=json.loads((OUT/'dealin_cases.json').read_text(encoding='utf-8'))
    selected=[]
    for cohort in RUNS:
        # Outcome-selected extreme cases illustrate mechanisms, not their prevalence.
        candidates=sorted([x for x in cases if x['cohort']==cohort and x['arm']=='v5' and not x['self_riichi']],
                          key=lambda x:(-x['paid'],x['seed'],x['seat']))
        selected.extend(candidates[:4])
    output=[]
    for case in selected:
        result=inspect_case(case,agents);output.append(result)
        print('case',json.dumps(result,ensure_ascii=True),flush=True)
    (OUT/'same_view_cases.json').write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8')


if __name__=='__main__':main()
