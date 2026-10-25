"""Training-only oracle. Hidden hands are used for targets, NEVER actor inputs."""
import numpy as np
from env_adapter import Candidate
from riichienv import HandEvaluator,Conditions,calculate_shanten


def oracle(env,view,x):
    n=len(x.indices)
    risk=np.zeros((n,3),dtype=np.float32)
    payment=np.zeros((n,3),dtype=np.float32)
    risk_mask=np.zeros((n,3),dtype=bool)
    loss_mask=np.zeros((n,3),dtype=bool)
    pid=view.player_id
    opponents=[(pid+i)%4 for i in (1,2,3)]
    # Safe early exit: without a winning shape no tile can be legally ronned.
    waits={p:set(HandEvaluator(list(env.hands[p]),env.melds[p]).get_waits())
        if len(env.hands[p])%3==1 and calculate_shanten(list(env.hands[p]))==0 else set()
        for p in opponents}
    for j,index in enumerate(x.indices):
        candidate=view.candidates[index]
        if candidate.kind!='discard': continue
        risk_mask[j]=True
        if not any(candidate.tile//4 in waits[p] for p in opponents): continue
        branch=env.clone()
        if set(branch.active_players)!={pid}: raise ValueError('Counterfactual discard must be a sole-actor turn')
        actions=branch.get_observation(pid).legal_actions()
        chosen=next(a for a in actions if Candidate.from_action(a).key()==candidate.key())
        response=branch.step({pid:chosen})
        for rel,p in enumerate(opponents):
            if p not in response: continue
            can_ron=any(Candidate.from_action(a).kind=='ron' for a in response[p].legal_actions())
            if not can_ron: continue  # Engine includes yaku and all forms of furiten.
            risk[j,rel]=1
            # Deliberately exclude unknown ura and situational bonuses. This is
            # ordinary visible-dora ron payment + honba, not final realized loss.
            result=HandEvaluator(list(env.hands[p]),env.melds[p]).calc(candidate.tile,
                list(view.dora_indicators),Conditions(riichi=view.riichi_declared[p],
                    player_wind=(p-view.oya)%4,round_wind=view.round_wind))
            if result.is_win:
                payment[j,rel]=(result.ron_agari+300*view.honba)/48000
                loss_mask[j,rel]=True
    return risk,payment,risk_mask,loss_mask
