"""2x2: frozen risk features versus auxiliary gradients into shared encoding.

The actor NEVER backpropagates through risk features. Every group learns an
auxiliary danger probe, on detached or live shared state. The provider is a
separate frozen B checkpoint, so the feature factor has identical numeric
values for a given observation irrespective of shared auxiliary supervision.
"""
from copy import deepcopy
from pathlib import Path

import torch

from ablation_policy import AblationAgent, AblationPolicy, tensor_hash
from defensive_policy import DefensivePolicy
from full_policy import FullGamePolicy

FORMAT='risk-stop-gradient-four-cell-v1'
SPECS={
    'F0G0':dict(risk_input=False,shared_aux_gradient=False),
    'F1G0':dict(risk_input=True,shared_aux_gradient=False),
    'F0G1':dict(risk_input=False,shared_aux_gradient=True),
    'F1G1':dict(risk_input=True,shared_aux_gradient=True),
}
PROVIDER='ablation_results/B/last.pth'


class StopGradientPolicy(AblationPolicy):
    def __init__(self,group,base=None,provider=None):
        if group not in SPECS:raise ValueError('Unknown stop-gradient group')
        super().__init__('A',base)
        self.group=group;self.factors=SPECS[group].copy()
        self.provider=provider if provider is not None else AblationAgent(checkpoint=PROVIDER).model
        self.provider.eval().requires_grad_(False)

    def train(self,mode=True):
        super().train(mode)
        self.provider.eval()
        return self

    def shared_parameters(self):
        return [p for name,p in self.named_parameters() if p.requires_grad and
                not name.startswith(('danger.','actor.'))]

    def policy_parameters(self):
        return [p for name,p in self.named_parameters() if p.requires_grad and not name.startswith('danger.')]

    def predict(self,tiles,global_state,actions,mask,tokens,context,base_logits=None,provider_probabilities=None):
        h=self.encode_history(tiles,tokens)
        state=self.state(torch.cat((global_state,h,context,self.board(tiles.flatten(1))),-1))
        expanded=state[:,None].expand(-1,actions.shape[1],-1)
        target=torch.cat((expanded,actions[:,:,12:47],actions[:,:,81:82],actions[:,:,119:]),-1)
        risk=self.danger(target if self.factors['shared_aux_gradient'] else target.detach())
        if base_logits is None:
            with torch.no_grad():base_logits=self.base(tiles,global_state,actions,mask)[0]
        if self.factors['risk_input']:
            if provider_probabilities is None:
                with torch.no_grad():
                    provider_probabilities=self.provider.predict(tiles,global_state,actions,mask,tokens,context,
                                                                 base_logits=base_logits)['risk_logits'].sigmoid()
            risk_features=provider_probabilities.detach()*actions[:,:,0:1]
        else:risk_features=actions.new_zeros((*actions.shape[:2],3))
        # Payment/rank inputs are off in all four cells: isolate danger features.
        features=torch.cat((actions,expanded,actions.new_zeros((*actions.shape[:2],4)),
                            risk_features,actions.new_zeros((*actions.shape[:2],3))),-1)
        logits=(base_logits.detach()+self.actor(features).squeeze(-1)).masked_fill(~mask,-torch.inf)
        return dict(logits=logits,risk_logits=risk,loss_scaled=None,rank_logits=None,
                    risk_target=target,actor_features=features)


def matched_models(seed):
    torch.manual_seed(seed)
    template=AblationPolicy('A',AblationAgent(checkpoint='ablation_results/B/last.pth').model.base)
    provider=AblationAgent(checkpoint=PROVIDER).model.eval().requires_grad_(False)
    models={}
    for group in SPECS:
        model=StopGradientPolicy(group,deepcopy(template.base),provider)
        model.load_state_dict({**model.state_dict(),**template.state_dict()})
        models[group]=model
    return models


def save(model,path,**metadata):
    torch.save(dict(format=FORMAT,group=model.group,factors=model.factors,
        width=model.base.core.width,use_local_patterns=model.base.core.use_local_patterns,
        state_dict=model.state_dict(),**metadata),path)


class StopGradientAgent(AblationAgent):
    def __init__(self,checkpoint=None,model=None):
        if checkpoint is not None:
            saved=torch.load(Path(checkpoint),map_location='cpu',weights_only=True)
            if saved.get('format')!=FORMAT or saved['factors']!=SPECS[saved['group']]:
                raise ValueError('Unsupported four-cell checkpoint')
            base=DefensivePolicy(FullGamePolicy(saved['width'],saved['use_local_patterns']))
            # The embedded provider makes the saved model self-contained.
            provider=AblationPolicy('B',deepcopy(base))
            model=StopGradientPolicy(saved['group'],base,provider)
            model.load_state_dict(saved['state_dict'])
        if model is None:raise ValueError('Provide checkpoint/model')
        self.model=model.eval()
