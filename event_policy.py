"""Public sequence actor with trained risk, conditional base-loss and rank heads."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from defensive_policy import DefensivePolicy, DefensiveAgent, encode_defensive
from full_policy import FullGamePolicy, encode, collate

FORMAT='public-event-multitask-v1'
LENGTH=96
EVENTS=('pad','start_kyoku','tsumo','dahai','reach','reach_accepted','chi','pon','daiminkan','ankan','kakan','dora')


def tile_type(pai):
    if pai is None or pai=='?': return 34
    if pai in ('E','S','W','N','P','F','C'): return 27+('E','S','W','N','P','F','C').index(pai)
    return 'mps'.index(pai[1])*9+int(pai[0])-1


def sequence(view):
    rows=[]
    for kind,actor,pai,tsumogiri,target,consumed in view.public_events[-LENGTH:]:
        if kind not in EVENTS[1:]: continue
        # Defense in depth: a draw's identity is NEVER used even on a forged view.
        if kind=='tsumo': pai=None
        rows.append([EVENTS.index(kind),(actor-view.player_id)%4 if actor>=0 else 4,
            tile_type(pai),int(tsumogiri),int(pai is not None and pai.endswith('r')),
            (target-view.player_id)%4 if target>=0 else 4,
            *([tile_type(t) for t in consumed[:4]]+[34]*4)[:4]])
    if not rows: rows=[[1,4,34,0,0,4,34,34,34,34]]
    tokens=np.zeros((LENGTH,10),dtype=np.int16)
    tokens[:len(rows)]=rows
    draws=sum(e[0]=='tsumo' for e in view.public_events)
    context=np.array([(view.round_wind*4+view.kyoku_number-1)/12,
        max(0,70-draws)/70,view.player_id/3,min(len(view.public_events),256)/256],dtype=np.float32)
    return tokens,context


class EventPolicy(nn.Module):
    def __init__(self,base=None):
        super().__init__()
        self.base=base if base is not None else DefensivePolicy()
        self.event_kind=nn.Embedding(len(EVENTS),12,padding_idx=0)
        self.event_actor=nn.Embedding(5,4)
        self.event_tile=nn.Embedding(35,12)
        self.event_input=nn.Linear(12+4+12+2+4+12,32)
        self.history=nn.GRU(32,24,batch_first=True)
        self.board=nn.Sequential(nn.Linear(34*20,32),nn.GELU())
        # Global32 + history24 + public context4 + own/public board32.
        self.state=nn.Sequential(nn.Linear(92,48),nn.GELU())
        self.rank=nn.Linear(48,4)
        # Target onehot35, red flag and public/state context.
        self.danger=nn.Sequential(nn.Linear(48+36+24,48),nn.GELU(),nn.Linear(48,3))
        self.loss=nn.Sequential(nn.Linear(48+36+24,48),nn.GELU(),nn.Linear(48,3))
        self.actor=nn.Sequential(nn.Linear(143+48+4+6,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)
        nn.init.constant_(self.danger[-1].bias,-3.)
        nn.init.constant_(self.loss[-1].bias,-2.)

    def predict(self,tiles,global_state,actions,mask,tokens,context):
        tokens=tokens.long()
        embedded=torch.cat((self.event_kind(tokens[:,:,0]),self.event_actor(tokens[:,:,1]),
            self.event_tile(tokens[:,:,2]),tokens[:,:,3:5].to(tiles.dtype),
            self.event_actor(tokens[:,:,5]),self.event_tile(tokens[:,:,6:10]).mean(2)),-1)
        output,_=self.history(F.gelu(self.event_input(embedded)))
        lengths=(tokens[:,:,0]!=0).sum(1).clamp_min(1)
        h=output[torch.arange(len(tokens)),lengths-1]
        state=self.state(torch.cat((global_state,h,context,self.board(tiles.flatten(1))),-1))
        rank=self.rank(state)
        expanded=state[:,None].expand(-1,actions.shape[1],-1)
        target=torch.cat((expanded,actions[:,:,12:47],actions[:,:,81:82],actions[:,:,119:]),-1)
        risk=self.danger(target)
        loss=F.softplus(self.loss(target))  # payment / 48000, conditional on legal ron
        rankfeatures=rank.softmax(-1)[:,None].expand(-1,actions.shape[1],-1)
        discard_risk=risk.sigmoid()*actions[:,:,0:1]
        features=torch.cat((actions,expanded,rankfeatures,discard_risk,discard_risk*loss),-1)
        old,_=self.base(tiles,global_state,actions,mask)
        logits=(old+self.actor(features).squeeze(-1)).masked_fill(~mask,-torch.inf)
        return dict(logits=logits,risk_logits=risk,loss_scaled=loss,rank_logits=rank)


def inputs(items):
    # item = (Encoded, tokens, public_context)
    base=collate([i[0] for i in items])
    return (*base,torch.tensor(np.stack([i[1] for i in items]),dtype=torch.long),
            torch.tensor(np.stack([i[2] for i in items]),dtype=torch.float32))


class EventAgent:
    def __init__(self,model=None,checkpoint=None):
        if checkpoint is not None:
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if saved['format']!=FORMAT: raise ValueError('Unsupported event policy format')
            base=DefensivePolicy(FullGamePolicy(saved['width'],saved['use_local_patterns']))
            model=EventPolicy(base); model.load_state_dict(saved['state_dict'])
        if model is None: raise ValueError('Provide model or checkpoint')
        self.model=model.eval()

    def choose(self,view):
        basic=encode(view)
        if len(basic.indices)==1: return basic.indices[0]
        x=encode_defensive(view); tokens,context=sequence(view)
        with torch.inference_mode():
            prediction=self.model.predict(*inputs([(x,tokens,context)]))
        return x.indices[int(prediction['logits'][0].argmax())]


def save(model,path,**metadata):
    torch.save(dict(format=FORMAT,width=model.base.core.width,
        use_local_patterns=model.base.core.use_local_patterns,state_dict=model.state_dict(),
        history_length=LENGTH,**metadata),path)
