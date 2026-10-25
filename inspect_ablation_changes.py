"""Small, explicitly selected public-state examples of changed game decisions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ablation_policy import AblationAgent
from defensive_policy import DefensiveAgent, INDEX, encode_defensive
from env_adapter import MatchAdapter
from event_policy import inputs,sequence
from full_policy import action_features
from riichienv.convert import tid_to_mjai
from train_ablation import write_json


def describe(view,index,x,out):
    c=view.candidates[index]
    encoded=action_features(c,view.drawn_tile)
    j=next(j for j,i in enumerate(x.indices) if np.array_equal(action_features(view.candidates[i],view.drawn_tile),encoded))
    row=x.actions[j]
    return dict(kind=c.kind,tile=tid_to_mjai(c.tile) if c.tile is not None else None,
        after_shanten=float(row[INDEX['shanten']]*6) if c.kind=='discard' else None,
        ukeire=float(row[INDEX['ukeire']]*136) if c.kind=='discard' else None,
        safe_all_riichi=bool(row[INDEX['safe_all_riichi']]) if c.kind=='discard' else None,
        min_ron_points=float(row[INDEX['min_ron_points']]*48000) if c.kind=='discard' else None,
        probability_under_new_model=float(out['logits'][0].softmax(-1)[j]),
        risk=out['risk_logits'][0,j].sigmoid().tolist() if out['risk_logits'] is not None and c.kind=='discard' else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('ablation_results'))
    parser.add_argument('--examples',type=int,default=3)
    args=parser.parse_args();torch.set_num_threads(2)
    config=json.loads((args.directory/'config.json').read_text(encoding='utf-8'))
    base=DefensiveAgent(checkpoint='defensive_results/best.pth');result={}
    for name in config['variants']:
        model=AblationAgent(checkpoint=args.directory/name/'last.pth').model
        cases=[];examined=0
        for path in sorted((args.directory/'match_traces'/name/'frozen_neural').glob('seed*.json')):
            rec=json.loads(path.read_text(encoding='utf-8'));seat=int(path.stem.rsplit('seat',1)[1]);adapter=MatchAdapter(rec['seed'])
            for step,batch in enumerate(rec['actions']):
                views=adapter.views()
                if seat in views and len(views[seat].candidates)>1:
                    v=views[seat];actual=next(i for i,c in enumerate(v.candidates) if c.key()==batch[str(seat)])
                    old=base.choose(v);examined+=1
                    if not np.array_equal(action_features(v.candidates[actual],v.drawn_tile),action_features(v.candidates[old],v.drawn_tile)):
                        x=encode_defensive(v);tokens,context=sequence(v)
                        with torch.inference_mode():out=model.predict(*inputs([(x,tokens,context)]))
                        new_info=describe(v,actual,x,out);old_info=describe(v,old,x,out)
                        unsafe_regression=(v.candidates[actual].kind=='discard' and
                            x.actions[0,INDEX['best_shanten']]*6>=1.99 and
                            any(v.riichi_declared[p] for p in range(4) if p!=seat) and
                            not v.riichi_declared[seat] and old_info['safe_all_riichi'] and not new_info['safe_all_riichi'])
                        cases.append(dict(seed=rec['seed'],seat=seat,step=step,new=new_info,baseline=old_info,
                            weak_hand_genbutsu_regression=bool(unsafe_regression),public_view=asdict(v)))
                        if len(cases)>=args.examples:break
                choices={pid:next(i for i,c in enumerate(view.candidates) if c.key()==batch[str(pid)])
                         for pid,view in views.items()}
                adapter.step(choices)
            if len(cases)>=args.examples:break
        result[name]=dict(examined_own_decisions_in_scanned_prefixes=examined,examples=cases)
        print(name,'changed examples',len(cases),'examined prefix decisions',examined,flush=True)
    write_json(args.directory/'decision_change_cases.json',dict(groups=result,
        selection='first differing decisions in sorted frozen-neural development traces; stops after N examples',
        representative_action_flip_rate=False,used_for_training_or_checkpoint_selection=False,
        hidden_hands_or_wall_in_snapshots=False))


if __name__=='__main__':main()
