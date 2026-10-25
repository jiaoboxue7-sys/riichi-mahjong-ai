"""Case audit: action changes are observations; raw neural logits must match."""
import json
from pathlib import Path

import torch

from ablation_policy import tensor_hash
from danger_calibration import CalibrationAgent, sha
from defensive_policy import encode_defensive
from diagnose_event_policy import load_case
from event_policy import sequence, inputs
from train_ablation import write_json
from riichienv.convert import tid_to_mjai


def main():
    torch.set_num_threads(2)
    root=Path('calibration_results'); checkpoint=Path('ablation_results/B/last.pth')
    agents={m:CalibrationAgent(checkpoint,m,None if m=='raw' else root/(m+'.json'),audit=True)
            for m in ('raw','platt','isotonic')}
    before={m:tensor_hash(a.model.network.state_dict()) for m,a in agents.items()}
    report=dict(checkpoint_sha256=sha(checkpoint),calibrator_sha256={m:sha(root/(m+'.json')) for m in ('platt','isotonic')},
                network_tensor_sha256_before=before,cases={},expected_action_changes_are_not_failures=True)
    for step in (64,415,433,528):
        view=load_case(step);x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
        outputs={m:a.model.predict(*inp) for m,a in agents.items()}
        entries={};raw=outputs['raw']['risk_logits'];ref_features=agents['raw'].model.audit_features[0]
        for mode,out in outputs.items():
            original,features=agents[mode].model.audit_features
            assert torch.equal(raw,out['risk_logits'])
            assert torch.equal(outputs['raw']['loss_scaled'],out['loss_scaled'])
            assert torch.equal(original,ref_features)
            assert torch.equal(original[:,:,:195],features[:,:,:195])
            assert torch.equal(features[:,:,198:],features[:,:,195:198]*out['loss_scaled'])
            j=int(out['logits'][0].argmax());candidate=view.candidates[x.indices[j]]
            assert inp[3][0,j]
            entries[mode]=dict(choice=dict(kind=candidate.kind,tile=tid_to_mjai(candidate.tile) if candidate.tile is not None else None),
                changed_vs_raw=j!=int(outputs['raw']['logits'][0].argmax()),
                raw_danger_logits_sha256=tensor_hash({'raw_danger_logits':out['risk_logits']}),
                raw_danger_logits=out['risk_logits'][0].tolist(),probabilities=out['risk_probabilities'][0].tolist(),
                actor_action_logits=out['logits'][0].tolist(),original_features_equal_raw=True,
                all_non_probability_actor_features_identical=True)
        report['cases'][str(step)]=entries
        print(f'step={step} raw logit[0]={raw[0,0].tolist()} choices='+str({m:e['choice'] for m,e in entries.items()}),flush=True)
    after={m:tensor_hash(a.model.network.state_dict()) for m,a in agents.items()}
    assert before==after and len(set(before.values()))==1
    report.update(network_tensor_sha256_after=after,raw_logits_bitwise_equal=True,network_frozen=True,completed=True,
                  changed_case_counts={m:sum(c[m]['changed_vs_raw'] for c in report['cases'].values()) for m in agents})
    write_json(root/'regression_report.json',report)


if __name__=='__main__':main()
