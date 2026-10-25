"""Human BC plus supervised public-history risk/loss/final-rank prediction."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from defensive_policy import DefensiveAgent, ranking_pairs,ranking_loss
from event_policy import EventPolicy,EventAgent,inputs,save
from full_policy import Encoded,KINDS
from train_defensive_policy import augment as augment_board


ROOT=Path('tenhou_data/events_v1')


def batches(records,rng=None,batch_size=128):
    records=list(records)
    if rng is not None:rng.shuffle(records)
    for start in range(0,len(records),8):
        items=[]
        for record in records[start:start+8]:
            with np.load(ROOT/'shards'/(record['id']+'.npz')) as src:
                d={n:src[n].copy() for n in src.files}
            for j,label in enumerate(d['labels']):
                lo,hi=d['offsets'][j:j+2]
                x=Encoded(d['tiles'][j].astype(np.float32),d['global_state'][j].astype(np.float32),d['actions'][lo:hi].astype(np.float32),())
                items.append(((x,d['tokens'][j],d['public_context'][j]),int(label),int(d['kinds'][j]),
                    d['risk'][lo:hi],d['payments'][lo:hi],d['risk_mask'][lo:hi],d['loss_mask'][lo:hi],int(d['rank'][j])))
        if rng is not None:rng.shuffle(items)
        for j in range(0,len(items),batch_size):
            rows=items[j:j+batch_size]; inp=inputs([r[0] for r in rows]); n,a=inp[3].shape
            target={name:torch.zeros((n,a,3),dtype=(torch.bool if 'mask' in name else torch.float32))
                for name in ('risk','payments','risk_mask','loss_mask')}
            for b,row in enumerate(rows):
                for k,name in enumerate(target):target[name][b,:len(row[3])]=torch.as_tensor(row[3+k].copy())
            target.update(labels=torch.tensor([r[1] for r in rows]),kinds=torch.tensor([r[2] for r in rows]),rank=torch.tensor([r[7] for r in rows]))
            yield inp,target


def augment(inp,permutation):
    board=augment_board(inp[:4],permutation)
    order=torch.tensor([s*9+n for s in permutation for n in range(9)]+list(range(27,35)))
    inverse=order.argsort()
    tokens=inp[4].clone()
    for column in (2,6,7,8,9):tokens[:,:,column]=inverse[tokens[:,:,column]]
    return (*board,tokens,inp[5])


def binary_metrics(y,p,prior):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    clipped=np.clip(p,1e-7,1-1e-7)
    result=dict(exposures=len(y),positive=int(y.sum()),prevalence=float(y.mean()),
        brier=float(np.mean((p-y)**2)),constant_train_prior_brier=float(np.mean((prior-y)**2)),
        nll=float(-np.mean(y*np.log(clipped)+(1-y)*np.log(1-clipped))))
    order=np.argsort(p,kind='stable');sp=p[order];sy=y[order]
    ends=np.r_[np.flatnonzero(np.diff(sp))+1,len(sp)];starts=np.r_[0,ends[:-1]]
    counts=np.add.reduceat(sy,starts)
    positives=y.sum();negatives=len(y)-positives
    auc=(np.sum(counts*(starts+1+ends)/2)-positives*(positives+1)/2)/max(1,positives*negatives)
    tp=np.cumsum(counts[::-1]);total=np.cumsum((ends-starts)[::-1])
    ap=np.sum(counts[::-1]/max(1,positives)*tp/total)
    result.update(auroc=float(auc),average_precision=float(ap))
    ece=0.;calibration=[]
    for k in range(10):
        mask=(p>=k/10)&((p<(k+1)/10) if k<9 else (p<=1))
        if mask.any():
            predicted=float(p[mask].mean());actual=float(y[mask].mean())
            ece+=mask.mean()*abs(predicted-actual)
            calibration.append(dict(bin=k,count=int(mask.sum()),predicted=predicted,actual=actual))
    result.update(ece10=float(ece),calibration=calibration)
    return result


def metrics(model,records,weights,prior,mean_payment):
    model.eval();totals=np.zeros(5);count=correct=rankcorrect=scorerankcorrect=0
    risks=[];truth=[];payments=[];predpayments=[];rankconf=[];ranktruth=[]
    with torch.inference_mode():
        for inp,t in batches(records):
            out=model.predict(*inp)
            ce=F.cross_entropy(out['logits'],t['labels'],reduction='none');w=weights[t['kinds']]
            totals[0]+=float((ce*w).sum());totals[1]+=float(w.sum())
            count+=len(ce);correct+=int((out['logits'].argmax(-1)==t['labels']).sum())
            rm=t['risk_mask'];lm=t['loss_mask']
            risks.append(out['risk_logits'].sigmoid()[rm].numpy());truth.append(t['risk'][rm].numpy())
            payments.append(t['payments'][lm].numpy()*48000);predpayments.append(out['loss_scaled'][lm].numpy()*48000)
            rankloss=F.cross_entropy(out['rank_logits'],t['rank'],reduction='sum')
            totals[2]+=float(rankloss);rankcorrect+=int((out['rank_logits'].argmax(-1)==t['rank']).sum())
            rankconf.append(out['rank_logits'].softmax(-1).numpy());ranktruth.append(t['rank'].numpy())
            scores=inp[1][:,:4];pid=(inp[5][:,2]*3).round().long()
            ranks=torch.zeros(len(pid),dtype=torch.long)
            for relative in (1,2,3):
                other=(pid+relative)%4
                ranks+=((scores[:,relative]>scores[:,0])|((scores[:,relative]==scores[:,0])&(other<pid))).long()
            scorerankcorrect+=int((ranks==t['rank']).sum())
    y,p=np.concatenate(truth),np.concatenate(risks)
    pay,pred=np.concatenate(payments),np.concatenate(predpayments)
    rankp,ranky=np.concatenate(rankconf),np.concatenate(ranktruth)
    return dict(samples=count,action_accuracy=correct/count,weighted_nll=totals[0]/totals[1],
        danger=binary_metrics(y,p,prior),conditional_base_loss=dict(labels=len(pay),
            mae_points=float(np.abs(pay-pred).mean()),rmse_points=float(np.sqrt(np.mean((pay-pred)**2))),
            train_mean_baseline_mae=float(np.abs(pay-mean_payment).mean())),
        rank=dict(accuracy=rankcorrect/count,current_score_rank_baseline_accuracy=scorerankcorrect/count,
            nll=totals[2]/count,uniform_nll=float(np.log(4)),
            brier=float(np.mean(np.sum((rankp-np.eye(4)[ranky])**2,axis=1)))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--output',type=Path,default=Path('event_results'))
    args=p.parse_args()
    if args.epochs<1:p.error('epochs must be positive')
    if (args.output/'best.pth').exists():p.error('Choose a new output directory; checkpoints are preserved')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(20261022)
    rng=np.random.default_rng(20261022)
    manifest=json.loads((ROOT/'dataset_manifest.json').read_text())
    sets={s:[r for r in manifest['games'] if r['split']==s] for s in ('train','validation','test')}
    for s,records in sets.items():
        if len(records)!=manifest['summary'][s]['games']:raise ValueError('Incomplete dataset')
    for r in manifest['games']:
        if hashlib.sha256((ROOT/'shards'/(r['id']+'.npz')).read_bytes()).hexdigest()!=r['shard_sha256']:raise ValueError('Shard checksum mismatch')
    counts=Counter();positive=exposures=0;payment_total=payment_n=0
    for r in sets['train']:
        counts.update(r['label_counts']);positive+=r['risk_positive'];exposures+=r['risk_exposures']
        with np.load(ROOT/'shards'/(r['id']+'.npz')) as d:
            payment_total+=float(d['payments'][d['loss_mask']].astype(float).sum())*48000;payment_n+=int(d['loss_mask'].sum())
    prior=positive/exposures;mean_payment=payment_total/payment_n
    maximum=max(counts.values());weights=torch.tensor([min(5.,(maximum/max(1,counts[k]))**.5) for k in KINDS])
    baseline=Path('defensive_results/best.pth');model=EventPolicy(DefensiveAgent(checkpoint=baseline).model)
    config=dict(seed=20261022,epochs=args.epochs,batch_size=128,base_lr=.00003,new_lr=.0005,
        risk_weight=1.,loss_weight=.5,rank_weight=.25,defense_weight=.3,shape_weight=.15,
        initialization=str(baseline),baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        dataset_sha256=hashlib.sha256((ROOT/'dataset_manifest.json').read_bytes()).hexdigest(),
        selection='validation action weighted NLL + .2 risk NLL + .05 loss MSE/48000^2 + .1 rank NLL',
        train_risk_prior=prior,train_mean_conditional_base_payment=mean_payment,
        auxiliary_heads_trained=True,rank_is_state_value_not_counterfactual_action_value=True,
        class_weights=dict(zip(KINDS,weights.tolist())),
        runtime=dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.cuda.is_available()),
        conditional_loss_label=manifest['loss_target'],
        actor_inputs='own/public only; no oracle labels',regression_cases_used_for_selection=False,
        code_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in
            ('event_policy.py','event_labels.py','train_event_policy.py','env_adapter.py')})
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    save(model,args.output/'initial.pth',**{**config,'auxiliary_heads_trained':False,'stage':'zero_actor_untrained_auxiliary_heads'})
    baseids={id(p) for p in model.base.parameters()}
    optimizer=torch.optim.AdamW([dict(params=model.base.parameters(),lr=config['base_lr']),
        dict(params=[p for p in model.parameters() if id(p) not in baseids],lr=config['new_lr'])],weight_decay=.01)
    best=float('inf');history=[];before=model.base.core.block.attention.qkv.weight.detach().clone();started=time.time()
    for epoch in range(args.epochs):
        model.train();losses=[]
        for inp,t in batches(sets['train'],rng):
            inp=augment(inp,rng.permutation(3).tolist());out=model.predict(*inp)
            w=weights[t['kinds']];ce=(F.cross_entropy(out['logits'],t['labels'],reduction='none')*w).sum()/w.sum()
            rm,lm=t['risk_mask'],t['loss_mask']
            risk=F.binary_cross_entropy_with_logits(out['risk_logits'][rm],t['risk'][rm]) if rm.any() else out['risk_logits'].sum()*0
            loss=F.smooth_l1_loss(out['loss_scaled'][lm],t['payments'][lm]) if lm.any() else out['loss_scaled'].sum()*0
            rank=F.cross_entropy(out['rank_logits'],t['rank'])
            defense,shape=ranking_pairs(inp[2],inp[3])
            objective=ce+risk+.5*loss+.25*rank+.3*ranking_loss(out['logits'],defense)+.15*ranking_loss(out['logits'],shape)
            optimizer.zero_grad();objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            losses.append(float(objective.detach()))
        validation=metrics(model,sets['validation'],weights,prior,mean_payment)
        # RMSE is in points; convert to normalized MSE for comparable scaling.
        selection=validation['weighted_nll']+.2*validation['danger']['nll']+.05*(validation['conditional_base_loss']['rmse_points']/48000)**2+.1*validation['rank']['nll']
        row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),selection=selection,validation=validation);history.append(row)
        if selection<best:
            best=selection;save(model,args.output/'best.pth',epoch=epoch+1,**config)
        (args.output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        print(f'epoch={epoch+1} selection={selection:.4f} action={validation["action_accuracy"]:.4f} risk_auc={validation["danger"]["auroc"]:.4f} rank_acc={validation["rank"]["accuracy"]:.4f}',flush=True)
    save(model,args.output/'last.pth',epoch=args.epochs,**config)
    bestmodel=EventAgent(checkpoint=args.output/'best.pth').model
    initialmodel=EventAgent(checkpoint=args.output/'initial.pth').model
    head_changes={}
    for name in ('history','danger','loss','rank','actor','board'):
        initial_params=dict(getattr(initialmodel,name).named_parameters())
        head_changes[name]=sum(float((p.detach()-initial_params[n].detach()).square().sum())
            for n,p in getattr(bestmodel,name).named_parameters())**.5
    delta=bestmodel.base.core.block.attention.qkv.weight.detach()-before
    report=dict(config=config,best_epoch=torch.load(args.output/'best.pth',weights_only=True)['epoch'],
        test=metrics(bestmodel,sets['test'],weights,prior,mean_payment),elapsed_seconds=time.time()-started,
        qkv_changes={n:float(v.norm()) for n,v in zip(('Q','K','V'),delta.chunk(3,dim=0))},head_changes=head_changes)
    (args.output/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('complete',json.dumps(report),flush=True)


if __name__=='__main__':main()
