"""Post-fit audit over every held-out decision; no optimization or fitting."""
import json
from pathlib import Path

import torch

from ablation_policy import tensor_hash
from danger_calibration import CalibrationAgent, sha
from run_danger_calibration import checked_records
from train_ablation import write_json
from train_event_policy import ROOT, batches


def main():
    torch.set_num_threads(2);root=Path('calibration_results')
    pre=json.loads((root/'preregistration.json').read_text(encoding='utf-8'))
    agents={m:CalibrationAgent(pre['checkpoint'],m,None if m=='raw' else root/(m+'.json'),audit=True)
            for m in ('raw','platt','isotonic')}
    before={m:tensor_hash(a.model.network.state_dict()) for m,a in agents.items()}
    artifact_before={m:sha(root/(m+'.json')) for m in ('platt','isotonic')}
    records=checked_records(json.loads((ROOT/'dataset_manifest.json').read_text(encoding='utf-8')),'test')
    n=0;exposures=0;changed={m:0 for m in agents};examples=[];raw_values={m:[] for m in agents}
    for inp,target in batches(records):
        outputs={m:a.model.predict(*inp) for m,a in agents.items()}
        ref=outputs['raw'];raw_features=agents['raw'].model.audit_features[0]
        for m,out in outputs.items():
            assert torch.equal(ref['risk_logits'],out['risk_logits'])
            assert torch.equal(ref['loss_scaled'],out['loss_scaled'])
            assert torch.equal(raw_features,agents[m].model.audit_features[0])
            before_features,after_features=agents[m].model.audit_features
            assert torch.equal(before_features[:,:,:195],after_features[:,:,:195])
            assert torch.equal(after_features[:,:,198:],after_features[:,:,195:198]*out['loss_scaled'])
            raw_values[m].append(out['risk_logits'][target['risk_mask']].clone())
            diff=ref['logits'].argmax(-1)!=out['logits'].argmax(-1)
            changed[m]+=int(diff.sum())
            if m!='raw' and len(examples)<12:
                for i in diff.nonzero().flatten().tolist():
                    j,k=int(ref['logits'][i].argmax()),int(out['logits'][i].argmax())
                    examples.append(dict(decision_offset=n+i,mode=m,raw_action=j,calibrated_action=k,
                        raw_risk_for_raw_action=ref['risk_logits'][i,j].sigmoid().tolist(),
                        calibrated_risk_for_raw_action=out['risk_probabilities'][i,j].tolist(),
                        raw_risk_for_new_action=ref['risk_logits'][i,k].sigmoid().tolist(),
                        calibrated_risk_for_new_action=out['risk_probabilities'][i,k].tolist()))
                    if len(examples)>=12:break
        n+=len(inp[0]);exposures+=int(target['risk_mask'].sum())
    after={m:tensor_hash(a.model.network.state_dict()) for m,a in agents.items()}
    hashes={m:tensor_hash({'raw_danger_logits':torch.cat(v)}) for m,v in raw_values.items()}
    assert before==after and len(set(before.values()))==1 and len(set(hashes.values()))==1
    assert all(sha(root/(m+'.json'))==v for m,v in artifact_before.items())
    report=dict(completed=True,decisions=n,risk_exposures=exposures,test_games=len(records),
                checkpoint_sha256=sha(pre['checkpoint']),calibrator_sha256=artifact_before,
                raw_danger_logits_sha256=hashes,all_raw_danger_logits_bitwise_identical=True,
                all_195_other_actor_features_bitwise_identical=True,unchanged_conditional_payments=True,
                network_tensor_sha256_before=before,network_tensor_sha256_after=after,
                changed_decisions=changed,changed_decision_examples=examples,network_frozen=True)
    write_json(root/'heldout_invariance_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='changed_decision_examples'},indent=2),flush=True)


if __name__=='__main__':main()
