"""Same-state discard outcomes on separate terminal traces, no rollout or updates."""
from evaluate_e45_frozen import OUT, init, verified, arena, e, torch, REF
from e_probe_data import CALIBRATION
from env_adapter import MatchAdapter,Candidate
from v6_public_context import encode_public
from v6_public_policy import collate_public
from e_preflight_iii import shape
from e_policy import fuse
from collections import Counter


@torch.inference_mode()
def main():
    init(*verified())
    player=arena.AGENTS['candidate']
    model=player.model
    totals=Counter()
    records=[]
    for i in range(128,160):
        path=CALIBRATION/'traces'/f'game_{i:06d}.json'
        data=e.load(path)
        seat=data['learner_seat']
        if data['seed']!=2510000000+i: raise ValueError(i)
        game=MatchAdapter(data['seed'])
        stats=Counter()
        for saved in data['actions']:
            views=game.views()
            choices={pid:next(j for j,c in enumerate(view.candidates) if c.key()==saved[str(pid)]) for pid,view in views.items()}
            if seat in views:
                v=views[seat]
                s=encode_public(v)
                if len(s.indices)>1 and all(v.candidates[k].kind=='discard' for k in s.indices):
                    batch=collate_public([s])
                    z,w,scores,l=model.components(*batch)
                    prior=model.prior(batch[1])
                    mean=player.means[round(float(prior[0,0]),2)][None]
                    cache={}
                    stats['n']+=1
                    for name,weights,beta in [('dynamic',w,1.),('mean',mean,1.),('prior',prior,1.),('double',w,2.)]:
                        pick=int(fuse(l,scores,batch[3],weights,model.scale,beta).argmax())
                        if pick not in cache:
                            obs=game.env.clone().step({seat:game.observations[seat].legal_actions()[s.indices[pick]]})
                            danger=any(Candidate.from_action(a).kind=='ron' for p,o in obs.items() if p!=seat for a in o.legal_actions())
                            cache[pick]=(int(danger),shape(batch[0][0],batch[2][0,pick]))
                        d,h=cache[pick]
                        stats[name+'_ron']+=d
                        stats[name+'_shanten']+=h
                        if name=='dynamic':
                            first=pick
                            risk=d
                        else:
                            stats[name+'_diff']+=int(pick!=first)
                            stats[name+'_extra']+=int(d>risk)
                            stats[name+'_avoid']+=int(d<risk)
            game.step(choices)
        if game.env.mjai_log!=data['mjai_events']: raise ValueError(i)
        totals.update(stats)
        records.append(dict(seed=data['seed'],sha=e.sha(path),stats=stats))
        if len(records)%8==0: print(len(records),flush=True)
    e.atomic_json(OUT/'offline.json',dict(totals=totals,records=records,script=e.sha(__file__),ref=e.sha(REF)))
    print(totals)


if __name__=='__main__':
    main()
