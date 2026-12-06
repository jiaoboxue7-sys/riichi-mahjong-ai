"""Independent E1-B sensitivity and mixed-action diagnostic."""
import json
from datetime import datetime
from collections import Counter
import torch
from e_preflight_iii_safe import panel, E1B
from e_policy import heads, variances, scale_from_rows, fuse
from train_e1b import risk_head
from e_gate_features import phase_prior
from e_probe_data import CAL_FILES, CALIBRATION
from train_e import E1, provenance, check_heads, pool, sha, load
from v6_public_policy import load_public_checkpoint
from env_adapter import ROOT

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    meta=provenance(); ck=check_heads(meta)
    manifest=load(E1B/'manifest.json')
    assert manifest['parent']==meta and sha(E1B/'best.pt')==load(E1B/'complete.json')['best_sha256']
    bc=torch.load(E1B/'best.pt',map_location='cpu',weights_only=True)
    assert bc['e1']==sha(E1/'best.pt')
    base,_=load_public_checkpoint(pool.BASE);base.eval()
    old=heads(base.width).eval();old.load_state_dict(ck['heads'])
    risk=risk_head(base.width).eval();risk.load_state_dict(bc['risk'])
    cal=panel(list(enumerate(CAL_FILES)),2510000000,base,old,risk,bc['offset'])
    scale=scale_from_rows(variances(cal['scores'],cal['mask']))
    result={'games':64,'indices':list(range(32,96)),'scale':scale.tolist(),'e1b':sha(E1B/'best.pt'),
            'seed_range':[2510000032,2510000095],'traces':[], 'states':0,'mixed_states':0,'mixed_by_type':{},
            'mixed_gap_sum':0,'mixed_old_gap_sum':0,'beta':{str(x):{'changed':0,'prior_equal':0,'transfer5':0,'mixed_changed':0,'mixed_type_changed':0,'mixed_safety_removed':0} for x in (.25,1.,2.,4.)}}
    kinds=Counter()
    for start in range(32,96,8):
        paths=[(i,CALIBRATION/'traces'/f'game_{i:06d}.json') for i in range(start,start+8)]
        for i,f in paths:
            assert sha(f) not in meta['traces'] and sha(f) not in meta['calibration_source']
            result['traces'].append(sha(f))
        p=panel(paths,2510000000,base,old,risk,bc['offset'])
        m=p['mask'];a=p['actions'];scores=p['scores'];logits=p['logits'];prior=phase_prior(p['state'])
        disc=(a[:,:,0]>0.5)&m; other=(~disc)&m
        mixed=disc.any(1)&other.any(1)
        oldscores=old(p['features']).sigmoid()
        def means(s,mask): return (s*mask).sum(1)/mask.sum(1).clamp_min(1)
        gap=means(scores[:,:,1],disc)-means(scores[:,:,1],other)
        oldgap=means(oldscores[:,:,1],disc)-means(oldscores[:,:,1],other)
        result['states']+=len(m);result['mixed_states']+=int(mixed.sum())
        result['mixed_gap_sum']+=float(gap[mixed].sum());result['mixed_old_gap_sum']+=float(oldgap[mixed].sum())
        for j,name in enumerate(('discard','chi','pon','daiminkan','ron','riichi','tsumo','pass','ankan','kakan','kyushu_kyuhai','kita')):
            if j: kinds[name]+=int((a[:,:,j].bool()&m&mixed[:,None]).any(1).sum())
        origin=logits.argmax(1)
        for beta in (.25,1.,2.,4.):
            r=result['beta'][str(beta)]
            z=fuse(logits,scores,m,prior,scale,beta);idx=z.argmax(1)
            eq=fuse(logits,scores,m,torch.full_like(prior,1/3),scale,beta).argmax(1)
            changed=torch.zeros(len(m),dtype=torch.bool)
            for i in range(3):
                for j in range(3):
                    if i==j: continue
                    w=prior.clone();w[:,i]-=.05;w[:,j]+=.05
                    changed|=fuse(logits,scores,m,w,scale,beta).argmax(1)!=idx
            zero=scores.clone();zero[:,:,1]=torch.where(mixed[:,None],torch.zeros_like(zero[:,:,1]),zero[:,:,1])
            safe=fuse(logits,zero,m,prior,scale,beta).argmax(1)
            typ=a.gather(1,idx[:,None,None].expand(-1,1,a.shape[-1]))[:,0,:12].argmax(1)
            origtyp=a.gather(1,origin[:,None,None].expand(-1,1,a.shape[-1]))[:,0,:12].argmax(1)
            r['changed']+=int((idx!=origin).sum());r['prior_equal']+=int((idx!=eq).sum())
            r['transfer5']+=int(changed.sum());r['mixed_changed']+=int(((idx!=origin)&mixed).sum())
            r['mixed_type_changed']+=int(((typ!=origtyp)&mixed).sum())
            r['mixed_safety_removed']+=int(((idx!=safe)&mixed).sum())
        print('games',start+8-32,flush=True)
    result['mixed_by_type']=dict(kinds)
    result['mixed_gap_mean']=result.pop('mixed_gap_sum')/max(1,result['mixed_states'])
    result['mixed_old_gap_mean']=result.pop('mixed_old_gap_sum')/max(1,result['mixed_states'])
    out=ROOT/'diagnostics'/('e_independent_safe_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    result['script_sha256']=sha(__file__)
    (out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(out,flush=True);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
