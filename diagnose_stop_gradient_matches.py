"""Save first matched public-state policy divergences for the four simple effects."""
from dataclasses import asdict
import json
from pathlib import Path

import torch

from ablation_policy import tensor_hash
from defensive_policy import encode_defensive
from env_adapter import MatchAdapter
from event_policy import inputs,sequence
from stop_gradient_policy import StopGradientAgent,SPECS
from train_ablation import write_json
from riichienv.convert import tid_to_mjai


def main():
    torch.set_num_threads(2);root=Path('stop_gradient_results')
    report=json.loads((root/'match_report.json').read_text(encoding='utf-8'))
    lookup={(r['group'],r['style'],r['seed'],r['seat']):r['path'] for r in report['trace_audit']}
    agents={g:StopGradientAgent(checkpoint=root/g/'last.pth') for g in SPECS}
    pairs={'input_at_G0':('F1G0','F0G0'),'input_at_G1':('F1G1','F0G1'),
           'gradient_at_F0':('F0G1','F0G0'),'gradient_at_F1':('F1G1','F1G0')}
    result=dict(completed=True,trajectory_changes={},examples=[],
                caution='Final score differences reflect entire diverging trajectories, not isolated causal value of one discard')
    for name,(new,reference) in pairs.items():
        for style in ('frozen_neural','speed','cautious','calling'):
            changes=[]
            for (group,s,seed,seat),path in lookup.items():
                if (group,s)!=(new,style):continue
                a=json.loads(Path(lookup[reference,s,seed,seat]).read_text(encoding='utf-8'))
                b=json.loads(Path(path).read_text(encoding='utf-8'))
                if a['actions']==b['actions']:continue
                changes.append(dict(seed=seed,seat=seat,reference_rank=a['result']['ranks'][seat],
                    new_rank=b['result']['ranks'][seat],reference_score=a['result']['scores'][seat],new_score=b['result']['scores'][seat]))
                if sum(e['comparison']==name for e in result['examples'])>=2:continue
                step=next(i for i,(aa,bb) in enumerate(zip(a['actions'],b['actions'])) if aa!=bb)
                assert {p for p in a['actions'][step] if a['actions'][step][p]!=b['actions'][step][p]}=={str(seat)}
                adapter=MatchAdapter(seed)
                for batch in a['actions'][:step]:
                    views=adapter.views()
                    adapter.step({pid:next(i for i,c in enumerate(v.candidates) if c.key()==batch[str(pid)]) for pid,v in views.items()})
                view=adapter.views()[seat];x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
                with torch.inference_mode():
                    out={g:agent.model.predict(*inp) for g,agent in agents.items()}
                    provider={g:agent.model.provider.predict(*inp)['risk_logits'] for g,agent in agents.items()}
                assert all(torch.equal(v,provider['F0G0']) for v in provider.values())
                for g,record in ((reference,a),(new,b)):
                    j=int(out[g]['logits'][0].argmax());assert view.candidates[x.indices[j]].key()==record['actions'][step][str(seat)]
                candidates=[]
                for j,i in enumerate(x.indices):
                    candidate=view.candidates[i]
                    candidates.append(dict(kind=candidate.kind,tile=None if candidate.tile is None else tid_to_mjai(candidate.tile),
                        provider_danger_logits=provider['F0G0'][0,j].tolist(),
                        auxiliary_danger_probabilities={g:o['risk_logits'][0,j].sigmoid().tolist() for g,o in out.items()},
                        actor_risk_inputs={g:o['actor_features'][0,j,195:198].tolist() for g,o in out.items()},
                        selected={g:int(o['logits'][0].argmax())==j for g,o in out.items()}))
                result['examples'].append(dict(comparison=name,reference=reference,new=new,style=style,seed=seed,seat=seat,step=step,
                    view=asdict(view),hand=[tid_to_mjai(t) for t in view.hand],
                    discards=[[tid_to_mjai(t) for t in river] for river in view.discards],candidates=candidates,
                    provider_logits_bitwise_identical=True,provider_logits_sha256=tensor_hash({'provider':provider['F0G0']})))
            result['trajectory_changes'][name+'/'+style]=dict(changed_matches=len(changes),outcomes=changes)
    write_json(root/'decision_change_report.json',result)
    print('MATCHED PUBLIC-STATE DIVERGENCE AUDIT COMPLETE',flush=True)


if __name__=='__main__':main()
