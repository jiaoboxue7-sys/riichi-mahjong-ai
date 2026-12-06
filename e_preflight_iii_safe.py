"""E-Preflight III. Frozen E1-B diagnostic, no training or new matches."""
import copy
import json
from datetime import datetime
import torch
from torch.nn.utils.rnn import pad_sequence
from env_adapter import ROOT
from train_e import E1, TRACES, check_heads, provenance, pool, sha, load
from train_e1b import risk_head, combined_logits
from e_outcomes import split
from e_probe_data import replay, CAL_FILES
from e_policy import heads, features, variances, scale_from_rows, fuse, EPolicy
from e_gate_features import phase_prior, gate_features
from e_preflight import gradient_check
from v6_public_policy import load_public_checkpoint, collate_public, PublicContextPolicy
from riichienv import calculate_shanten

E1B = ROOT/'rl_runs/e1b_20261204_034253_204219'
AUDIT = ROOT/'diagnostics/e_defense_20261204_033631_159509'


@torch.no_grad()
def panel(paths, start_seed, base, old, risk, bias, audit=False):
    records=[]
    for i,path in paths:
        samples=replay(path,start_seed+i)
        checks=load(AUDIT/f'{i:04d}.json')['rows'] if audit else None
        if checks is not None and len(checks)!=len(samples):
            raise ValueError('Audit replay length differs')
        for j,(s,act,_) in enumerate(samples):
            row=checks[j] if checks is not None else None
            if row is not None and row['chosen']!=act:
                raise ValueError('Audit chosen action mismatch')
            records.append((s,act,row))
    entries=[]
    for start in range(0,len(records),32):
        items=records[start:start+32]
        b=collate_public([x[0] for x in items])
        logits,x=features(base,b)
        discard=b[2][...,0].bool() & b[3]
        scores=combined_logits(old,risk,bias,x,discard).sigmoid()
        mixed=discard.any(1) & ((~discard)&b[3]).any(1)
        scores[:,:,1]=torch.where(mixed[:,None],torch.zeros_like(scores[:,:,1]),scores[:,:,1])
        for k,(s,act,row) in enumerate(items):
            valid=b[3][k]
            entries.append((s,act,row,logits[k,valid],x[k,valid],scores[k,valid]))
    tiles,state,actions,mask=collate_public([x[0] for x in entries])
    logits=pad_sequence([x[3] for x in entries],batch_first=True,padding_value=-torch.inf)
    feats=pad_sequence([x[4] for x in entries],batch_first=True)
    scores=pad_sequence([x[5] for x in entries],batch_first=True)
    assert torch.equal(mask,torch.isfinite(logits))
    return dict(tiles=tiles,state=state,actions=actions,mask=mask,logits=logits,features=feats,scores=scores,
                chosen=torch.tensor([x[1] for x in entries]),audit=[x[2] for x in entries])


def shape(tiles, action):
    if action[0]!=1:
        return None
    counts=(tiles[:,0]*4).round().to(torch.int).tolist()
    tile=int(action[12:46].argmax())
    if counts[tile]<=0:
        raise ValueError('Discard absent from hand')
    hand=[4*k+j for k,n in enumerate(counts) for j in range(n)]
    hand.remove(4*tile)
    return calculate_shanten(hand)


def selected_stats(p,idx):
    danger=[]; shanten=[]
    for i,a in enumerate(idx.tolist()):
        row=p['audit'][i]
        risk=row['risk'].get(str(a))
        if risk is not None:
            danger.append(risk[0])
        v=shape(p['tiles'][i],p['actions'][i,a])
        if v is not None:
            shanten.append(v)
    return dict(discard_n=len(danger),immediate_ron=sum(danger),shanten_n=len(shanten),
                mean_shanten=sum(shanten)/len(shanten) if shanten else None)


def main():
    torch.set_num_threads(2)
    meta=provenance()
    ck=check_heads(meta)
    b=load(E1B/'complete.json')
    assert sha(E1B/'best.pt')==b['best_sha256']
    bc=torch.load(E1B/'best.pt',map_location='cpu',weights_only=True)
    assert bc['e1']==sha(E1/'best.pt') and bc['target']=='immediate_legal_ron'
    base,_=load_public_checkpoint(pool.BASE)
    base.eval()
    old=heads(base.width).eval(); old.load_state_dict(ck['heads'])
    risk=risk_head(base.width).eval(); risk.load_state_dict(bc['risk'])
    cal=panel(list(enumerate(CAL_FILES)),2510000000,base,old,risk,bc['offset'])
    scale=scale_from_rows(variances(cal['scores'],cal['mask']))
    indices=split()[1][:16]
    p=panel([(i,TRACES[i]) for i in indices],2520000000,base,old,risk,bc['offset'],True)
    state,mask,logits,scores=p['state'],p['mask'],p['logits'],p['scores']
    prior=phase_prior(state)
    group={'all':torch.ones(len(state),dtype=torch.bool),'riichi':state[:,5:8].bool().any(1),
           'leading':state[:,0]>state[:,1:4].amax(1),
           'trailing':state[:,0]<state[:,1:4].amax(1),
           'south4':state[:,13].bool() & state[:,35].bool()}
    baseidx=logits.argmax(1)
    report=dict(scope='Offline recorded states, no model updates',games=len(indices),states=len(state),indices=indices,
                scale=scale.tolist(),checkpoint=sha(E1B/'best.pt'), e1=sha(E1/'best.pt'),
                source_sha256=[sha(TRACES[i]) for i in indices],calibration_sha256=[sha(f) for f in CAL_FILES],
                baseline=selected_stats(p,baseidx),sweep=[])
    for beta in (.25,.5,1.,1.5,2.,3.,4.):
        fused=fuse(logits,scores,mask,prior,scale,beta)
        equal=fuse(logits,scores,mask,torch.full_like(prior,1/3),scale,beta)
        idx=fused.argmax(1)
        detail={}
        for name,m in group.items():
            n=int(m.sum()); detail[name]=dict(n=n,changed=int(((idx!=baseidx)&m).sum()),prior_vs_equal=int(((idx!=equal.argmax(1))&m).sum()))
        transfer=[]
        for step in (.01,.05,.10,.20):
            changed=torch.zeros(len(state),dtype=torch.bool)
            for i in range(3):
                for j in range(3):
                    if i==j: continue
                    w=prior.clone(); w[:,i]-=step; w[:,j]+=step
                    changed |= fuse(logits,scores,mask,w,scale,beta).argmax(1)!=idx
            transfer.append(dict(pp=step*100,changed=int(changed.sum())))
        report['sweep'].append(dict(beta=beta,groups=detail,transfer=transfer,chosen=selected_stats(p,idx)))
    model=EPolicy(PublicContextPolicy(base.width,1,2),heads(base.width),'E5')
    ctx=gate_features(state,p['tiles'],p['features'],scores,mask)
    report['gradient']=gradient_check(copy.deepcopy(model),ctx,state,scores,mask,logits,p['chosen'],scale)
    out=ROOT/'diagnostics'/('e_preflight_iii_safe_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(out,flush=True)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
