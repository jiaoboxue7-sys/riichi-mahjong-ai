"""Reusable manifest-driven full-game, replay, regression and inference harness."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time

import torch

from ablation_policy import tensor_hash
from danger_calibration import sha
from env_adapter import ENGINE_VERSION,RULE_FLAGS
from evaluate_stop_gradient_replication import initialize,play,audit_one
from strategy_followup_training import ROOT,COHORTS,read,validate
from stop_gradient_policy import StopGradientAgent
from train_ablation import write_json

EVALUATION_CODE=('mahjong_experiment.py','evaluate_stop_gradient_replication.py',
    'evaluate_ablation.py','evaluate_independent_calibration.py')


def load_cohort(name):
    root=ROOT/name;p=read(root/'preregistration.json');parent=validate(ROOT)
    assert p['parent_preregistration_sha256']==sha(ROOT/'preregistration.json')
    return root,p,parent


def checked_models(p,parent,keys):
    checkpoints={}
    for key in keys:
        if key=='defensive':continue
        spec=p['models'][key];r=read(spec['training_report']);c=r['config'];g=spec['group'];seed=spec['training_seed']
        assert r['completed'] and c['epochs']==12 and c['seed']==seed
        assert c['initial_full_hashes'][g]==parent['expected_initial_parameter_hashes'][str(seed)]
        ck=torch.load(spec['checkpoint'],map_location='cpu',weights_only=True)
        assert ck['group']==g and ck['seed']==seed and ck['epoch']==12 and ck['trained']
        if spec['preregistered_checkpoint_sha256']:assert sha(spec['checkpoint'])==spec['preregistered_checkpoint_sha256']
        m=StopGradientAgent(checkpoint=spec['checkpoint']).model
        assert tensor_hash(m.base.state_dict())==c['base_parameter_hash']
        assert tensor_hash(m.provider.state_dict())==c['provider_parameter_hash']
        checkpoints[key]=spec['checkpoint']
    return checkpoints


def jobs_for(root,p,parent,keys):
    checkpoints=checked_models(p,parent,keys);paths=[];jobs=[];signatures={}
    for key in keys:
        checkpoint='defensive_results/best.pth' if key=='defensive' else checkpoints[key]
        sig=dict(key=key,cohort=p['cohort'],checkpoint_sha256=sha(checkpoint),
            frozen_opponent_sha256=parent['base_sha256'],provider_sha256=parent['provider_sha256'],
            preregistration_sha256=sha(root/'preregistration.json'),parent_preregistration_sha256=sha(ROOT/'preregistration.json'),
            engine=ENGINE_VERSION,rules=RULE_FLAGS,seeds=p['evaluation_seeds'],styles=p['styles'],seats=p['seats'],
            scientific_source_sha256=parent['code_sha256'],evaluation_code_sha256={n:sha(n) for n in EVALUATION_CODE})
        folder=root/'match_traces'/key;sigpath=folder/'signature.json'
        if sigpath.exists():assert read(sigpath)==sig,'Evaluation source/protocol/cache mismatch'
        write_json(sigpath,sig);signatures[key]=sig
        for style in p['styles']:
            (folder/style).mkdir(parents=True,exist_ok=True)
            for seed in p['evaluation_seeds']:
                for seat in p['seats']:
                    path=folder/style/f'seed{seed}_seat{seat}.json'
                    item=(key,style,seed,seat,str(path),sig);paths.append(item)
                    if path.exists():
                        r=read(path);assert r['completed'] and r['seed']==seed and r['replication_signature']==sig
                    else:jobs.append(item)
    return checkpoints,paths,jobs,signatures


def generate(cohort,workers,keys=None):
    torch.set_num_threads(1);root,p,parent=load_cohort(cohort)
    allkeys=[*p['models'],'defensive'];keys=keys or allkeys
    assert len(set(keys))==len(keys) and set(keys)<=set(allkeys)
    checkpoints,paths,jobs,signatures=jobs_for(root,p,parent,keys)
    print(f'{cohort}: GENERATING {len(jobs)}; cached={len(paths)-len(jobs)}',flush=True)
    started=time.time()
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(checkpoints,)) as pool:
        for n,f in enumerate(as_completed([pool.submit(play,j) for j in jobs]),1):
            latest=f.result()
            if n%32==0:print(f'{cohort}: GAMES {n}/{len(jobs)} latest={latest}',flush=True)
    write_json(root/'generation_report.json',dict(completed=True,keys=keys,newly_generated=len(jobs),
        cached=len(paths)-len(jobs),seconds=time.time()-started,final_audit_pending=True))


def audit(cohort,workers):
    torch.set_num_threads(1);root,p,parent=load_cohort(cohort)
    keys=[*p['models'],'defensive'];_,paths,jobs,signatures=jobs_for(root,p,parent,keys)
    assert not jobs,'All preregistered games must be present'
    entries=[];layouts={};started=time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n,f in enumerate(as_completed([pool.submit(audit_one,j) for j in paths]),1):
            e=f.result()
            for layout in e.pop('layouts'):layouts.setdefault(layout,set()).add(e['seed'])
            entries.append(e)
            if n%128==0:print(f'{cohort}: REPLAY {n}/{len(paths)}',flush=True)
    reused={k:sorted(v) for k,v in layouts.items() if len(v)>1}
    assert not reused,'Cross-seed initial layout reuse'
    assert len(entries)==p['expected_games']
    entries.sort(key=lambda e:(e['key'],e['style'],e['seed'],e['seat']))
    write_json(root/'match_audit.json',dict(completed=True,unique_formal_records=len(entries),
        exact_replays_verified=len(entries),signatures=signatures,trace_audit=entries,
        layout_audit=dict(distinct_start_layouts=len(layouts),cross_seed_reused_start_layouts=0),
        seconds=time.time()-started))
    print(cohort+': ALL REPLAYS VERIFIED',flush=True)


def regression(cohort):
    from defensive_policy import DefensiveAgent,encode_defensive,INDEX
    from diagnose_event_policy import load_case
    from event_policy import inputs,sequence
    from train_stop_gradient import policy_objective,risk_objective
    from riichienv.convert import tid_to_mjai
    torch.set_num_threads(1);root,p,parent=load_cohort(cohort)
    checked_models(p,parent,list(p['models']))
    agents={k:StopGradientAgent(checkpoint=s['checkpoint']) for k,s in p['models'].items()}
    default=DefensiveAgent(checkpoint='defensive_results/best.pth')
    default_hash=tensor_hash(default.model.state_dict())
    before={k:tensor_hash(a.model.state_dict()) for k,a in agents.items()}
    report=dict(completed=False,cases={},gradient_routes={},default_parameter_hash=default_hash,
        no_fitting_or_selection_on_cases=True,strategic_action_changes_are_observations=True)
    old=read('stop_gradient_replication_results/regression_report.json')
    for step in (64,415,433,528):
        view=load_case(step);x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
        entries={};reference=None
        with torch.inference_mode():
            for key,agent in agents.items():
                m=agent.model;out=m.predict(*inp);raw=m.provider.predict(*inp)['risk_logits']
                assert torch.isfinite(out['logits'][inp[3]]).all() and torch.isfinite(raw).all()
                if reference is None:reference=raw
                assert torch.equal(raw,reference)
                assert tensor_hash(m.base.state_dict())==default_hash
                initial=StopGradientAgent(checkpoint=p['models'][key]['initial_checkpoint']).model
                assert torch.equal(initial.predict(*inp)['logits'],default.model(*inp[:4])[0])
                probability=raw.sigmoid()*inp[2][:,:,0:1]
                assert torch.equal(out['actor_features'][:,:,195:198],probability if m.factors['risk_input'] else torch.zeros_like(probability))
                j=int(out['logits'][0].argmax());assert inp[3][0,j]
                candidate=view.candidates[x.indices[j]]
                choice=dict(kind=candidate.kind,tile=None if candidate.tile is None else tid_to_mjai(candidate.tile))
                group=p['models'][key]['group'];oldkey=f"{p['models'][key]['training_seed']}_{group}"
                previous=old['cases'][str(step)]['models'].get(oldkey)
                entries[key]=dict(choice=choice,legal=True,safe_all_riichi=bool(x.actions[j,INDEX['safe_all_riichi']]),
                    provider_raw_logit_sha256=tensor_hash({'logits':raw}),provider_raw_logit_sample=raw.flatten()[:9].tolist(),
                    changed_from_previous_G0_training=(None if previous is None else choice!=previous['choice']))
        report['cases'][str(step)]=entries
    view=load_case(433);x=encode_defensive(view);t,c=sequence(view);inp=inputs([(x,t,c)])
    n,a=inp[3].shape
    target=dict(labels=torch.tensor([0]),kinds=torch.tensor([0]),risk=torch.ones(n,a,3),risk_mask=torch.ones(n,a,3,dtype=torch.bool))
    for key,agent in agents.items():
        m=agent.model;m.zero_grad(set_to_none=True)
        policy_objective(m.predict(*inp),target,inp,torch.ones(12)).backward()
        assert all(x.grad is None for x in m.danger.parameters())
        assert all(x.grad is None for x in m.provider.parameters())
        assert any(x.grad is not None and x.grad.count_nonzero()>0 for x in m.shared_parameters())
        m.zero_grad(set_to_none=True);risk_objective(m.predict(*inp),target).backward()
        transmitted=any(x.grad is not None and x.grad.count_nonzero()>0 for x in m.shared_parameters())
        assert transmitted==m.factors['shared_aux_gradient']
        assert any(x.grad is not None and x.grad.count_nonzero()>0 for x in m.danger.parameters())
        assert all(x.grad is None for x in m.base.parameters())
        m.zero_grad(set_to_none=True)
        report['gradient_routes'][key]=dict(actor_to_shared=True,actor_to_provider=False,actor_to_aux_head=False,
            risk_to_shared=transmitted,risk_to_head=True)
    assert before=={k:tensor_hash(a.model.state_dict()) for k,a in agents.items()}
    validate(ROOT)
    report.update(completed=True,models_reloaded=len(agents),all_weights_unchanged_during_regression=True,
        provider_raw_logits_bitwise_identical=True,initial_policies_equal_default=True,base_and_provider_frozen=True)
    write_json(root/'regression_report.json',report)
    print(cohort+': REGRESSION COMPLETE',flush=True)


def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['generate','audit','regression']);p.add_argument('--cohort',required=True)
    p.add_argument('--directory',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--keys',nargs='+');a=p.parse_args()
    ROOT=a.directory
    if a.stage=='generate':generate(a.cohort,a.workers,a.keys)
    elif a.stage=='audit':audit(a.cohort,a.workers)
    else:regression(a.cohort)


if __name__=='__main__':main()
