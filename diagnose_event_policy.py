"""Known public-prefix case diagnosis, excluded from training and selection."""
import json
from pathlib import Path
import torch

from env_adapter import Candidate,DecisionView
from event_policy import EventAgent,sequence,inputs
from defensive_policy import DefensiveAgent,encode_defensive,INDEX
from riichienv.convert import tid_to_mjai


def load_case(step):
    fields=json.loads(Path('tests/fixtures/seed60102_event_public.json').read_text())['cases'][str(step)]
    fields['candidates']=tuple(Candidate(c['kind'],c['tile'],tuple(c['consume_tiles'])) for c in fields['candidates'])
    return DecisionView(**fields)


def main():
    torch.set_num_threads(2)
    old=DefensiveAgent(checkpoint='defensive_results/best.pth');new=EventAgent(checkpoint='event_results/best.pth')
    results={}
    for step in (64,415,433,528):
        v=load_case(step);x=encode_defensive(v);t,c=sequence(v)
        with torch.inference_mode():out=new.model.predict(*inputs([(x,t,c)]))
        entries=[]
        for j,i in enumerate(x.indices):
            a=v.candidates[i]
            entries.append(dict(kind=a.kind,tile=tid_to_mjai(a.tile) if a.tile is not None else None,
                probability=float(out['logits'][0].softmax(-1)[j]),
                legal_ron_risk=out['risk_logits'][0,j].sigmoid().tolist(),
                conditional_base_payment=(out['loss_scaled'][0,j]*48000).tolist(),
                after_shanten=float(x.actions[j,INDEX['shanten']]*6),
                safe_all_riichi=bool(x.actions[j,INDEX['safe_all_riichi']]),
                chosen=i==new.choose(v)))
        ai=old.choose(v)
        results[str(step)]=dict(current_choice=tid_to_mjai(v.candidates[ai].tile),
            rank_probabilities=out['rank_logits'][0].softmax(-1).tolist(),
            public_event_count=len(v.public_events),candidates=entries)
    Path('event_results/regression_outcomes.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
