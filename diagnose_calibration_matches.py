"""Find first real policy divergences on identical public histories."""
from dataclasses import asdict
import json
from pathlib import Path

import torch

from ablation_policy import tensor_hash
from danger_calibration import CalibrationAgent
from defensive_policy import encode_defensive
from env_adapter import MatchAdapter
from event_policy import inputs, sequence
from train_ablation import write_json
from riichienv.convert import tid_to_mjai


def main():
    torch.set_num_threads(2);root=Path('calibration_results')
    report=json.loads((root/'match_report.json').read_text(encoding='utf-8'))
    independent=json.loads((root/'independent_match_report.json').read_text(encoding='utf-8'))
    agents={m:CalibrationAgent(mode=m,calibrator=None if m=='raw' else root/(m+'.json')) for m in ('raw','platt','isotonic')}
    lookup={(r['cohort'],r['mode'],r['style'],r['seed'],r['seat']):r['path'] for r in report['trace_audit']}
    lookup.update({('independent',r['mode'],r['style'],r['seed'],r['seat']):r['path'] for r in independent['trace_audit']})
    result=dict(completed=True,trajectory_changes={},examples=[])
    for cohort in ('independent','fresh','development'):
        for mode in ('platt','isotonic'):
            for style in ('frozen_neural','speed','cautious','calling'):
                changes=[]
                for (c,m,s,seed,seat),path in lookup.items():
                    if (c,m,s)!=(cohort,mode,style):continue
                    raw=json.loads(Path(lookup[c,'raw',s,seed,seat]).read_text(encoding='utf-8'))
                    cal=json.loads(Path(path).read_text(encoding='utf-8'))
                    if raw['actions']==cal['actions']:continue
                    changes.append(dict(seed=seed,seat=seat,raw_rank=raw['result']['ranks'][seat],
                        calibrated_rank=cal['result']['ranks'][seat],raw_score=raw['result']['scores'][seat],
                        calibrated_score=cal['result']['scores'][seat]))
                    # Two examples for each mode/cohort, prioritizing neural foes.
                    if sum(e['cohort']==c and e['mode']==m for e in result['examples'])>=2:continue
                    step=next(i for i,(a,b) in enumerate(zip(raw['actions'],cal['actions'])) if a!=b)
                    assert {p for p in raw['actions'][step] if raw['actions'][step][p]!=cal['actions'][step][p]}=={str(seat)}
                    adapter=MatchAdapter(seed)
                    for batch in raw['actions'][:step]:
                        views=adapter.views()
                        choices={pid:next(i for i,a in enumerate(v.candidates) if a.key()==batch[str(pid)]) for pid,v in views.items()}
                        adapter.step(choices)
                    v=adapter.views()[seat];x=encode_defensive(v);t,ctx=sequence(v);inp=inputs([(x,t,ctx)])
                    outputs={k:a.model.predict(*inp) for k,a in agents.items()}
                    assert all(torch.equal(o['risk_logits'],outputs['raw']['risk_logits']) for o in outputs.values())
                    for k,trace in [('raw',raw),(mode,cal)]:
                        j=int(outputs[k]['logits'][0].argmax())
                        assert v.candidates[x.indices[j]].key()==trace['actions'][step][str(seat)]
                    candidates=[]
                    for j,i in enumerate(x.indices):
                        a=v.candidates[i]
                        candidates.append(dict(kind=a.kind,tile=None if a.tile is None else tid_to_mjai(a.tile),
                            raw_danger_logits=outputs['raw']['risk_logits'][0,j].tolist(),
                            probabilities={k:o['risk_probabilities'][0,j].tolist() for k,o in outputs.items()},
                            selected={k:int(o['logits'][0].argmax())==j for k,o in outputs.items()},
                            conditional_payment_points=(outputs['raw']['loss_scaled'][0,j]*48000).tolist()))
                    result['examples'].append(dict(cohort=c,mode=m,style=s,seed=seed,seat=seat,step=step,
                        view=asdict(v),hand=[tid_to_mjai(a) for a in v.hand],
                        discards=[[tid_to_mjai(a) for a in river] for river in v.discards],candidates=candidates,
                        raw_logits_bitwise_identical=True,raw_logits_sha256=tensor_hash({'raw':outputs['raw']['risk_logits']})))
                result['trajectory_changes'][cohort+'/'+mode+'/'+style]=dict(changed_matches=len(changes),outcomes=changes)
    write_json(root/'decision_change_report.json',result)
    print(json.dumps({k:v['changed_matches'] for k,v in result['trajectory_changes'].items()},indent=2),flush=True)


if __name__=='__main__':main()
