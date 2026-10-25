"""Matched training, separate clipping prevents auxiliary-gradient norm leakage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from ablation_policy import tensor_hash
from defensive_policy import ranking_pairs,ranking_loss
from full_policy import KINDS
from stop_gradient_policy import SPECS,PROVIDER,matched_models,save
from train_ablation import write_json,metrics_many
from train_event_policy import ROOT,augment,batches

DIRECTORY=Path('stop_gradient_results')
SEEDS=[120000000+104729*i for i in range(8)]


def policy_objective(out,target,inp,weights):
    w=weights[target['kinds']]
    ce=(F.cross_entropy(out['logits'],target['labels'],reduction='none')*w).sum()/w.sum()
    defense,shape=ranking_pairs(inp[2],inp[3])
    return ce+.3*ranking_loss(out['logits'],defense)+.15*ranking_loss(out['logits'],shape)


def risk_objective(out,target):
    mask=target['risk_mask']
    return (F.binary_cross_entropy_with_logits(out['risk_logits'][mask],target['risk'][mask])
            if mask.any() else out['risk_logits'].sum()*0)


def clip_and_step(model,opt):
    # One global clip would let a detached head change policy update magnitude.
    policy_norm=torch.nn.utils.clip_grad_norm_(model.policy_parameters(),1.,error_if_nonfinite=True)
    head_norm=torch.nn.utils.clip_grad_norm_(model.danger.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(policy_norm),float(head_norm)


def gradient_diagnostic(model,out,target,policy_loss):
    shared=model.shared_parameters()
    mask=target['risk_mask']
    live=model.danger(out['risk_target'])
    risk=(F.binary_cross_entropy_with_logits(live[mask],target['risk'][mask]) if mask.any() else live.sum()*0)
    a=torch.autograd.grad(policy_loss,shared,retain_graph=True,allow_unused=True)
    b=torch.autograd.grad(risk,shared,retain_graph=True,allow_unused=True)
    a=torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p,g in zip(shared,a)])
    b=torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p,g in zip(shared,b)])
    an,bn=float(a.norm()),float(b.norm())
    return dict(policy_norm=an,counterfactual_auxiliary_norm=bn,
        counterfactual_cosine=float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-20)),
        shared_auxiliary_gradient_transmitted=model.factors['shared_aux_gradient'],
        actual_auxiliary_shared_norm=bn if model.factors['shared_aux_gradient'] else 0.)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DIRECTORY)
    parser.add_argument('--seed',type=int,default=20261027)
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--groups',nargs='+',choices=list(SPECS),default=list(SPECS))
    parser.add_argument('--benchmark-batches',type=int,default=0)
    args=parser.parse_args()
    if args.epochs<1 or args.threads<1 or len(set(args.groups))!=len(args.groups):parser.error('Positive budget and unique groups required')
    torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True)
    manifest_path=ROOT/'dataset_manifest.json';manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    sets={s:[r for r in manifest['games'] if r['split']==s] for s in ('train','validation','test')}
    for a,b in (('train','validation'),('train','test'),('validation','test')):
        if set(r['id'] for r in sets[a])&set(r['id'] for r in sets[b]):raise ValueError('Split overlap')
    for r in manifest['games']:
        if hashlib.sha256((ROOT/'shards'/(r['id']+'.npz')).read_bytes()).hexdigest()!=r['shard_sha256']:
            raise ValueError('Shard mismatch')
    counts=Counter();pos=exposures=0
    for r in sets['train']:counts.update(r['label_counts']);pos+=r['risk_positive'];exposures+=r['risk_exposures']
    weights=torch.tensor([min(5.,(max(counts.values())/max(1,counts[k]))**.5) for k in KINDS])
    models={g:m for g,m in matched_models(args.seed).items() if g in args.groups};base=next(iter(models.values())).base
    provider=next(iter(models.values())).provider
    before_base=tensor_hash(base.state_dict());before_provider=tensor_hash(provider.state_dict())
    optimizers={g:torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0005,weight_decay=.01) for g,m in models.items()}
    if args.benchmark_batches:
        started=time.perf_counter()
        for j,(inp,target) in enumerate(batches(sets['train'][:8])):
            with torch.no_grad():
                frozen=base(*inp[:4])[0];prob=provider.predict(*inp,base_logits=frozen)['risk_logits'].sigmoid()
            for g,m in models.items():
                opt=optimizers[g];opt.zero_grad(set_to_none=True)
                out=m.predict(*inp,base_logits=frozen,provider_probabilities=prob)
                loss=policy_objective(out,target,inp,weights)+risk_objective(out,target)
                loss.backward();clip_and_step(m,opt)
            if j+1>=args.benchmark_batches:break
        print(json.dumps(dict(batches=j+1,groups=len(models),threads=args.threads,seconds=time.perf_counter()-started)),flush=True)
        return
    if (args.output/'config.json').exists():parser.error('Fresh directory required; preserve old experiments')
    args.output.mkdir(parents=True,exist_ok=True)
    config=dict(seed=args.seed,epochs=args.epochs,groups=list(models),specs=SPECS,batch_size=128,lr=.0005,weight_decay=.01,
        initialization='same new event/actor/danger tensors; frozen defensive base; zero residual actor last layer',
        head_training='all cells learn danger BCE; G0 detaches target, G1 allows shared risk gradient',
        policy_features='F1 frozen B provider raw sigmoid only; F0 zero; always detached; payment/rank zero in all cells',
        clipping='policy/shared norm clipped separately from auxiliary head, max_norm=1 each in every cell',
        objective='weighted BC + .3 defense + .15 shape + unweighted risk BCE; no payment/rank supervision',
        provider_checkpoint=PROVIDER,provider_checkpoint_sha256=hashlib.sha256(Path(PROVIDER).read_bytes()).hexdigest(),
        provider_parameter_hash=before_provider,base_parameter_hash=before_base,
        dataset_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        split_ids={s:[r['id'] for r in records] for s,records in sets.items()},class_weights=dict(zip(KINDS,weights.tolist())),
        train_risk_prior=pos/exposures,evaluation_seeds=SEEDS,seats=list(range(4)),
        opponents=['speed','cautious','calling','frozen_neural'],
        primary='frozen_neural mean rank; contrasts input at G0/G1 and shared risk gradient at F0/F1; factorial interaction',
        matched_pairs=[['F1G0','F0G0'],['F1G1','F0G1'],['F0G1','F0G0'],['F1G1','F1G0']],
        checkpoint_for_games='last.pth at common fixed epoch; no selection on validation/test/games',
        secondary_checkpoint='best_validation_bc.pth, not used for primary games',
        training_replicates=1,single_seed_exploratory=True,calibration=False,reinforcement_learning=False,
        test_used_for_fit_or_selection=False,regression_used_for_fit_or_selection=False,
        gradient_probes='first training batch per epoch, counterfactual live risk gradient; diagnostic only',
        initial_full_hashes={g:tensor_hash(m.state_dict()) for g,m in models.items()},
        parameters={g:dict(total=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)) for g,m in models.items()},
        runtime=dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.cuda.is_available(),threads=args.threads),
        code_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in
            ('stop_gradient_policy.py','train_stop_gradient.py','ablation_policy.py','train_ablation.py','train_event_policy.py','event_policy.py','env_adapter.py')})
    assert len(set(config['initial_full_hashes'].values()))==1
    write_json(args.output/'config.json',config)
    initial={g:{n:p.detach().clone() for n,p in m.named_parameters() if p.requires_grad} for g,m in models.items()}
    for g,m in models.items():
        (args.output/g).mkdir(exist_ok=True)
        save(m,args.output/g/'initial.pth',seed=args.seed,epoch=0,trained=False)
    history={g:[] for g in models};best={g:float('inf') for g in models};rng=np.random.default_rng(args.seed)
    steps=0;batch_digest=hashlib.sha256();started=time.perf_counter();probes=[]
    for epoch in range(args.epochs):
        epoch_time=time.perf_counter();totals={g:[] for g in models}
        for m in models.values():m.train()
        for j,(inp,target) in enumerate(batches(sets['train'],rng)):
            inp=augment(inp,rng.permutation(3).tolist())
            for tensor in (*inp,target['labels'],target['risk'],target['risk_mask']):batch_digest.update(tensor.numpy().tobytes())
            with torch.no_grad():
                frozen=base(*inp[:4])[0];prob=provider.predict(*inp,base_logits=frozen)['risk_logits'].sigmoid()
            for g,m in models.items():
                opt=optimizers[g];opt.zero_grad(set_to_none=True)
                out=m.predict(*inp,base_logits=frozen,provider_probabilities=prob)
                bc=policy_objective(out,target,inp,weights);risk=risk_objective(out,target);loss=bc+risk
                if not torch.isfinite(loss):raise FloatingPointError(g)
                if j==0:probes.append(dict(epoch=epoch+1,group=g,**gradient_diagnostic(m,out,target,bc)))
                loss.backward();pn,hn=clip_and_step(m,opt)
                totals[g].append([float(bc.detach()),float(risk.detach()),pn,hn])
            steps+=1
        validation=metrics_many(models,sets['validation'],weights,pos/exposures,0.,base)
        for g,m in models.items():
            assert tensor_hash(m.base.state_dict())==before_base
            assert tensor_hash(m.provider.state_dict())==before_provider
            row=dict(epoch=epoch+1,steps=steps,shared_batch_digest=batch_digest.hexdigest(),
                training=dict(zip(('policy_loss','risk_loss','policy_grad_norm_before_clip','head_grad_norm_before_clip'),np.mean(totals[g],axis=0).tolist())),validation=validation[g])
            history[g].append(row)
            if validation[g]['weighted_nll']<best[g]:
                best[g]=validation[g]['weighted_nll'];save(m,args.output/g/'best_validation_bc.pth',seed=args.seed,epoch=epoch+1,trained=True)
            save(m,args.output/g/'last.pth',seed=args.seed,epoch=epoch+1,trained=True)
            write_json(args.output/g/'history.json',history[g])
        write_json(args.output/'gradient_diagnostics.json',probes)
        print(json.dumps(dict(epoch=epoch+1,steps=steps,seconds=time.perf_counter()-epoch_time,
            validation={g:dict(acc=v['action_accuracy'],nll=v['weighted_nll'],auc=v['danger']['auroc']) for g,v in validation.items()})),flush=True)
    # Test only after all final epoch checkpoints have been persisted.
    test=metrics_many(models,sets['test'],weights,pos/exposures,0.,base)
    changes={}
    for g,m in models.items():
        now=dict(m.named_parameters())
        changes[g]=dict(base_unchanged=tensor_hash(m.base.state_dict())==before_base,
            provider_unchanged=tensor_hash(m.provider.state_dict())==before_provider,steps=steps,batch_digest=batch_digest.hexdigest(),
            module_l2={prefix:sum(float((now[n].detach()-p).square().sum()) for n,p in initial[g].items() if n.startswith(prefix+'.'))**.5
                       for prefix in ('event_kind','event_actor','event_tile','event_input','history','board','state','danger','actor')})
    write_json(args.output/'training_report.json',dict(completed=True,config=config,test=test,changes=changes,
        dataset_summary=manifest['summary'],elapsed_seconds=time.perf_counter()-started))
    print('TRAINING COMPLETE',flush=True)


if __name__=='__main__':main()
