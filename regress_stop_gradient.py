"""Audit held-out case actions and trained gradient routing without selection."""
import json
from pathlib import Path

import torch

from ablation_policy import AblationAgent,tensor_hash
from danger_calibration import sha
from defensive_policy import DefensiveAgent,encode_defensive,INDEX
from diagnose_event_policy import load_case
from event_policy import inputs,sequence
from stop_gradient_policy import StopGradientAgent,SPECS
from train_ablation import write_json
from train_stop_gradient import policy_objective,risk_objective
from riichienv.convert import tid_to_mjai


def main():
    torch.set_num_threads(2);root=Path('stop_gradient_results')
    training=json.loads((root/'training_report.json').read_text(encoding='utf-8'));config=training['config']
    agents={g:StopGradientAgent(checkpoint=root/g/'last.pth') for g in SPECS}
    initial_agents={g:StopGradientAgent(checkpoint=root/g/'initial.pth') for g in SPECS}
    refs={'B-raw':AblationAgent(checkpoint=config['provider_checkpoint']),
          'defensive':DefensiveAgent(checkpoint='defensive_results/best.pth')}
    report=dict(completed=False,checkpoint_sha256={g:sha(root/g/'last.pth') for g in SPECS},
        cases={},gradient_routes={},frozen_base_and_provider=True,action_changes_are_observations=True)
    full_before={g:tensor_hash(a.model.state_dict()) for g,a in agents.items()}
    for step in (64,415,433,528):
        view=load_case(step);x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
        with torch.inference_mode():outputs={g:a.model.predict(*inp) for g,a in agents.items()}
        with torch.inference_mode():
            baseline=next(iter(initial_agents.values())).model.base(*inp[:4])[0]
            for agent in initial_agents.values():assert torch.equal(agent.model.predict(*inp)['logits'],baseline)
        entries={}
        with torch.inference_mode():provider=next(iter(agents.values())).model.provider.predict(*inp)['risk_logits'].sigmoid()
        for g,out in outputs.items():
            model=agents[g].model;features=out['actor_features']
            assert torch.equal(features[:,:,198:],torch.zeros_like(features[:,:,198:]))
            expected=provider*inp[2][:,:,0:1] if model.factors['risk_input'] else torch.zeros_like(provider)
            assert torch.equal(features[:,:,195:198],expected)
            assert tensor_hash(model.base.state_dict())==config['base_parameter_hash']
            assert tensor_hash(model.provider.state_dict())==config['provider_parameter_hash']
            j=int(out['logits'][0].argmax());candidate=view.candidates[x.indices[j]]
            assert inp[3][0,j]
            entries[g]=dict(choice=dict(kind=candidate.kind,tile=None if candidate.tile is None else tid_to_mjai(candidate.tile)),
                auxiliary_danger_logits=out['risk_logits'][0].tolist(),
                actor_risk_inputs=features[0,:,195:198].tolist(),
                provider_danger_logits_sha256=tensor_hash({'provider':next(iter(agents.values())).model.provider.predict(*inp)['risk_logits']}),
                safe_all_riichi=bool(x.actions[j,INDEX['safe_all_riichi']]),
                after_shanten=float(x.actions[j,INDEX['shanten']]*6))
        for g,a in refs.items():
            candidate=view.candidates[a.choose(view)]
            entries[g]=dict(choice=dict(kind=candidate.kind,tile=None if candidate.tile is None else tid_to_mjai(candidate.tile)))
        report['cases'][str(step)]=entries
    # Use a real public case to probe nonzero trained actor weights and routing.
    view=load_case(433);x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
    n,a=inp[3].shape
    target=dict(labels=torch.tensor([0]),kinds=torch.tensor([0]),
                risk=torch.ones((n,a,3)),risk_mask=torch.ones((n,a,3),dtype=torch.bool))
    for g,agent in agents.items():
        model=agent.model;model.zero_grad(set_to_none=True)
        out=model.predict(*inp);policy_objective(out,target,inp,torch.ones(12)).backward()
        assert all(p.grad is None for p in model.danger.parameters())
        assert all(p.grad is None for p in model.provider.parameters())
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.shared_parameters())
        model.zero_grad(set_to_none=True)
        out=model.predict(*inp);risk_objective(out,target).backward()
        transmitted=any(p.grad is not None and p.grad.abs().sum()>0 for p in model.shared_parameters())
        assert transmitted==model.factors['shared_aux_gradient']
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.danger.parameters())
        assert all(p.grad is None for p in model.base.parameters())
        report['gradient_routes'][g]=dict(actor_to_auxiliary_head=False,actor_to_provider=False,
            risk_loss_to_shared=transmitted,risk_loss_to_head=True,actor_to_shared=True)
        model.zero_grad(set_to_none=True)
    assert full_before=={g:tensor_hash(a.model.state_dict()) for g,a in agents.items()}
    report.update(completed=True,all_networks_unchanged_during_regression=True,
        initial_policies_bitwise_equal_to_same_frozen_baseline=True,
        weak_case_528_safety={g:report['cases']['528'][g]['safe_all_riichi'] for g in SPECS},
        base_qkv_change_l2=0.,provider_logits_same_for_identical_observations=True,
        note='Newly trained shared encoders may differ across cells; auxiliary raw logits are NOT expected equal. Frozen provider logits must remain identical.')
    write_json(root/'regression_report.json',report)
    print(json.dumps({step:{g:e['choice'] for g,e in entries.items()} for step,entries in report['cases'].items()},indent=2),flush=True)


if __name__=='__main__':main()
