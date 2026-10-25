"""Post-training regression audit. Never used in fitting or checkpoint selection."""
import argparse
import json
from pathlib import Path

import torch

from ablation_policy import AblationAgent, SPECS, tensor_hash
from defensive_policy import DefensiveAgent, encode_defensive, INDEX
from diagnose_event_policy import load_case
from event_policy import inputs, sequence
from riichienv.convert import tid_to_mjai
from train_ablation import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('ablation_results'))
    args=parser.parse_args();torch.set_num_threads(2)
    baseline=DefensiveAgent(checkpoint='defensive_results/best.pth')
    base_hash=tensor_hash(baseline.model.state_dict())
    result={}
    config=json.loads((args.directory/'config.json').read_text(encoding='utf-8'))
    for name in config['variants']:
        agent=AblationAgent(checkpoint=args.directory/name/'last.pth')
        initial=AblationAgent(checkpoint=args.directory/name/'initial.pth')
        cases={}
        for step in (64,415,433,528):
            v=load_case(step);x=encode_defensive(v);t,c=sequence(v)
            with torch.inference_mode():out=agent.model.predict(*inputs([(x,t,c)]))
            chosen=agent.choose(v);baseline_chosen=baseline.choose(v)
            entries=[]
            for j,i in enumerate(x.indices):
                a=v.candidates[i]
                entries.append(dict(kind=a.kind,tile=tid_to_mjai(a.tile) if a.tile is not None else None,
                    probability=float(out['logits'][0].softmax(-1)[j]),
                    legal_ron_risk=out['risk_logits'][0,j].sigmoid().tolist() if out['risk_logits'] is not None else None,
                    conditional_base_payment=(out['loss_scaled'][0,j]*48000).tolist() if out['loss_scaled'] is not None else None,
                    after_shanten=float(x.actions[j,INDEX['shanten']]*6),
                    safe_all_riichi=bool(x.actions[j,INDEX['safe_all_riichi']]),chosen=i==chosen))
            selected=v.candidates[chosen];old_selected=v.candidates[baseline_chosen]
            cases[str(step)]=dict(chosen=tid_to_mjai(selected.tile) if selected.tile is not None else selected.kind,
                chosen_kind=selected.kind,
                baseline_chosen=tid_to_mjai(old_selected.tile) if old_selected.tile is not None else old_selected.kind,
                action_changed=chosen!=baseline_chosen,public_events=len(v.public_events),
                has_riichi_threat=any(v.riichi_declared[p] for p in range(4) if p!=v.player_id),
                candidates=entries)
        weak=next(e for e in cases['528']['candidates'] if e['chosen'])
        result[name]=dict(base_unchanged=tensor_hash(agent.model.base.state_dict())==base_hash,
            initial_base_unchanged=tensor_hash(initial.model.base.state_dict())==base_hash,
            known_defense_case_pass=weak['kind']=='discard' and weak['safe_all_riichi'],cases=cases)
    write_json(args.directory/'regression_outcomes.json',dict(groups=result,
        all_frozen_bases_identical=all(r['base_unchanged'] and r['initial_base_unchanged'] for r in result.values()),
        all_known_defense_cases_pass=all(r['known_defense_case_pass'] for r in result.values()),
        strategic_cases_recorded_not_forced=True,used_for_training_or_selection=False))
    print({n:dict(frozen=r['base_unchanged'],defense=r['known_defense_case_pass'],
                  choices={s:c['chosen'] for s,c in r['cases'].items()}) for n,r in result.items()},flush=True)


if __name__=='__main__':main()
