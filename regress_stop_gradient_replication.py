"""Audit six reloaded final models; record strategic action changes, never tune to cases."""
import json

import torch

from ablation_policy import tensor_hash
from danger_calibration import sha
from defensive_policy import DefensiveAgent, encode_defensive, INDEX
from diagnose_event_policy import load_case
from event_policy import inputs, sequence
from replicate_stop_gradient import ROOT, GROUPS, validate
from stop_gradient_policy import StopGradientAgent
from train_ablation import write_json
from train_stop_gradient import policy_objective, risk_objective
from riichienv.convert import tid_to_mjai


def main():
    torch.set_num_threads(1);prereg=validate(ROOT)
    training=json.loads((ROOT/'training_report.json').read_text(encoding='utf-8'));assert training['completed']
    agents={};initials={}
    for seed in prereg['training_seeds']:
        for group in GROUPS:
            key=f'{seed}_{group}';folder=ROOT/'runs'/str(seed)/group
            agents[key]=StopGradientAgent(checkpoint=folder/'last.pth')
            initials[key]=StopGradientAgent(checkpoint=folder/'initial.pth')
    baseline=DefensiveAgent(checkpoint='defensive_results/best.pth')
    default_parameter_hash=tensor_hash(baseline.model.state_dict())
    before={k:tensor_hash(a.model.state_dict()) for k,a in agents.items()}
    report=dict(completed=False,cases={},gradient_routes={},default_checkpoint_sha256=sha('defensive_results/best.pth'),
        action_changes_are_observations=True,fit_or_selection_on_cases=False)
    old=json.loads(open('stop_gradient_results/regression_report.json',encoding='utf-8').read())
    for step in (64,415,433,528):
        view=load_case(step);x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
        entries={};provider_raw=None
        with torch.inference_mode():
            for key,agent in agents.items():
                model=agent.model;out=model.predict(*inp)
                raw=model.provider.predict(*inp)['risk_logits']
                assert torch.isfinite(out['logits'][inp[3]]).all()
                assert torch.isfinite(out['risk_logits']).all() and torch.isfinite(raw).all()
                if provider_raw is None:provider_raw=raw
                assert torch.equal(raw,provider_raw)
                assert torch.equal(initials[key].model.predict(*inp)['logits'],baseline.model(*inp[:4])[0])
                config=training['reports'][key.split('_')[0]]['config']
                assert config['base_parameter_hash']==default_parameter_hash
                assert tensor_hash(model.base.state_dict())==config['base_parameter_hash']
                assert tensor_hash(model.provider.state_dict())==config['provider_parameter_hash']
                assert all(not p.requires_grad for p in model.base.parameters())
                assert all(not p.requires_grad for p in model.provider.parameters())
                features=out['actor_features'];risk=raw.sigmoid()*inp[2][:,:,0:1]
                assert torch.equal(features[:,:,195:198],risk if model.factors['risk_input'] else torch.zeros_like(risk))
                assert features[:,:,198:].count_nonzero()==0
                j=int(out['logits'][0].argmax());assert inp[3][0,j]
                candidate=view.candidates[x.indices[j]]
                choice=dict(kind=candidate.kind,tile=None if candidate.tile is None else tid_to_mjai(candidate.tile))
                group=key.split('_')[1]
                entries[key]=dict(choice=choice,legal=True,safe_all_riichi=bool(x.actions[j,INDEX['safe_all_riichi']]),
                    after_shanten=float(x.actions[j,INDEX['shanten']]*6),
                    changed_from_previous_training_seed=choice!=old['cases'][str(step)][group]['choice'],
                    provider_raw_logit_sha256=tensor_hash({'logits':raw}),
                    provider_raw_logit_sample=raw.flatten()[:9].tolist(),
                    actor_risk_inputs=features[0,:,195:198].tolist())
        candidate=view.candidates[baseline.choose(view)]
        report['cases'][str(step)]=dict(models=entries,default_choice=dict(kind=candidate.kind,
            tile=None if candidate.tile is None else tid_to_mjai(candidate.tile)))
    # Real held-out public observation, synthetic targets used only to probe routing.
    view=load_case(433);x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
    n,a=inp[3].shape
    target=dict(labels=torch.tensor([0]),kinds=torch.tensor([0]),risk=torch.ones((n,a,3)),risk_mask=torch.ones((n,a,3),dtype=torch.bool))
    for key,agent in agents.items():
        model=agent.model;model.zero_grad(set_to_none=True)
        policy_objective(model.predict(*inp),target,inp,torch.ones(12)).backward()
        assert all(p.grad is None for p in model.danger.parameters())
        assert all(p.grad is None for p in model.provider.parameters())
        assert any(p.grad is not None and p.grad.count_nonzero()>0 for p in model.shared_parameters())
        model.zero_grad(set_to_none=True)
        risk_objective(model.predict(*inp),target).backward()
        assert all(p.grad is None for p in model.shared_parameters())
        assert any(p.grad is not None and p.grad.count_nonzero()>0 for p in model.danger.parameters())
        assert all(p.grad is None for p in model.base.parameters())
        model.zero_grad(set_to_none=True)
        report['gradient_routes'][key]=dict(actor_to_shared=True,actor_to_aux_head=False,actor_to_provider=False,
            risk_to_shared=False,risk_to_head=True)
    assert before=={k:tensor_hash(a.model.state_dict()) for k,a in agents.items()}
    validate(ROOT)
    report.update(completed=True,all_networks_unchanged_during_regression=True,
        all_six_initial_policies_bitwise_equal_to_frozen_default=True,
        frozen_provider_raw_logits_bitwise_identical_across_all_six=True,default_checkpoint_unchanged=True,
        all_six_frozen_bases_equal_current_default_parameters=True,default_parameter_hash=default_parameter_hash,
        base_qkv_change_l2=0.,models_reloaded=6)
    write_json(ROOT/'regression_report.json',report)
    print(json.dumps({step:{k:e['choice'] for k,e in d['models'].items()} for step,d in report['cases'].items()},indent=2),flush=True)


if __name__=='__main__':main()
