"""Independent spaced-seed full hanchan evaluation and parallel exact replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import torch

from ablation_policy import tensor_hash
from danger_calibration import sha
from defensive_policy import DefensiveAgent
from env_adapter import ENGINE_VERSION, RULE_FLAGS
from evaluate_ablation import trace_statistics
from evaluate_independent_calibration import round_layout
from match_agents import BaselineAgent
from play_match import run_match, replay_match
from replicate_stop_gradient import ROOT, GROUPS, SOURCES, validate
from stop_gradient_policy import StopGradientAgent
from style_opponents import CautiousAgent, CallingAgent
from train_ablation import write_json

CODE=(*SOURCES,'evaluate_stop_gradient_replication.py')
_AGENTS={}
_FROZEN=None


def initialize(checkpoints):
    global _AGENTS,_FROZEN
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    _FROZEN=DefensiveAgent(checkpoint='defensive_results/best.pth')
    _AGENTS={key:StopGradientAgent(checkpoint=p) for key,p in checkpoints.items()}
    _AGENTS['defensive']=_FROZEN


def play(job):
    key,style,seed,seat,path,signature=job
    agents={s:(BaselineAgent() if style=='speed' else CautiousAgent() if style=='cautious'
               else CallingAgent() if style=='calling' else _FROZEN) for s in range(4)}
    agents[seat]=_AGENTS[key]
    record=run_match(seed,agents)
    assert record['completed']
    record['replication_signature']=signature
    write_json(path,record)
    return key,style,seed,seat


def checkpoints_for(root, prereg, keys):
    result={}
    for seed in prereg['training_seeds']:
        run=root/'runs'/str(seed)
        for group in GROUPS:
            key=f'{seed}_{group}'
            if key not in keys: continue
            report=json.loads((run/'training_report.json').read_text(encoding='utf-8'))
            assert report['completed'] and report['config']['seed']==seed
            path=run/group/'last.pth'
            ck=torch.load(path,map_location='cpu',weights_only=True)
            assert ck['epoch']==12 and ck['seed']==seed and ck['trained'] and ck['group']==group
            agent=StopGradientAgent(checkpoint=path)
            assert tensor_hash(agent.model.base.state_dict())==report['config']['base_parameter_hash']
            assert tensor_hash(agent.model.provider.state_dict())==report['config']['provider_parameter_hash']
            result[key]=str(path)
    return result


def jobs_for(root,prereg,keys,checkpoints):
    paths=[];jobs=[];signatures={}
    for key in keys:
        checkpoint='defensive_results/best.pth' if key=='defensive' else checkpoints[key]
        signature=dict(key=key,checkpoint_sha256=sha(checkpoint),frozen_opponent_sha256=prereg['base_sha256'],
            provider_sha256=prereg['provider_sha256'],engine=ENGINE_VERSION,rules=RULE_FLAGS,
            seeds=prereg['evaluation_seeds'],styles=prereg['styles'],seats=prereg['seats'],
            preregistration_sha256=sha(root/'preregistration.json'),code_sha256={p:sha(p) for p in CODE})
        folder=root/'match_traces'/key;sigpath=folder/'signature.json'
        if sigpath.exists():assert json.loads(sigpath.read_text(encoding='utf-8'))==signature
        write_json(sigpath,signature);signatures[key]=signature
        for style in prereg['styles']:
            (folder/style).mkdir(parents=True,exist_ok=True)
            for seed in prereg['evaluation_seeds']:
                for seat in prereg['seats']:
                    path=folder/style/f'seed{seed}_seat{seat}.json'
                    item=(key,style,seed,seat,str(path),signature);paths.append(item)
                    if path.exists():
                        record=json.loads(path.read_text(encoding='utf-8'))
                        assert record['completed'] and record['seed']==seed and record['replication_signature']==signature
                    else:jobs.append(item)
    return paths,jobs,signatures


def audit_one(item):
    torch.set_num_threads(1)
    key,style,seed,seat,path,signature=item
    record=json.loads(Path(path).read_text(encoding='utf-8'))
    assert record['replication_signature']==signature
    assert record['seed']==seed and record['completed']
    replay_match(path)
    row=dict(style=style,**trace_statistics(record,seat))
    layouts=list({round_layout(e) for e in record['mjai_events'] if e['type']=='start_kyoku'})
    return dict(key=key,style=style,seed=seed,seat=seat,path=path,sha256=sha(path),row=row,layouts=layouts)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['generate','audit'])
    p.add_argument('--directory',type=Path,default=ROOT);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--keys',nargs='+');a=p.parse_args();root=a.directory
    torch.set_num_threads(1);prereg=validate(root)
    allkeys=[f'{s}_{g}' for s in prereg['training_seeds'] for g in GROUPS]+['defensive']
    keys=a.keys or allkeys
    assert len(set(keys))==len(keys) and set(keys)<=set(allkeys)
    checkpoints=checkpoints_for(root,prereg,keys)
    paths,jobs,signatures=jobs_for(root,prereg,keys,checkpoints)
    started=time.time()
    if a.stage=='generate':
        print(f'GENERATING {len(jobs)} games; cached={len(paths)-len(jobs)}',flush=True)
        with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,initargs=(checkpoints,)) as pool:
            for n,f in enumerate(as_completed([pool.submit(play,j) for j in jobs]),1):
                item=f.result()
                if n%16==0:print(f'GAMES {n}/{len(jobs)} latest={item}',flush=True)
        write_json(root/'logs'/('generation_'+('_'.join(keys) if len(keys)<7 else 'all')+'.json'),
            dict(completed=True,keys=keys,new_games=len(jobs),cached=len(paths)-len(jobs),seconds=time.time()-started))
        print('REQUESTED GAMES COMPLETE; FINAL INDEPENDENT REPLAY AUDIT PENDING',flush=True)
    else:
        assert keys==allkeys and not jobs, 'Final audit needs all 3584 games'
        entries=[];layouts={}
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for n,f in enumerate(as_completed([pool.submit(audit_one,j) for j in paths]),1):
                item=f.result()
                for layout in item.pop('layouts'):layouts.setdefault(layout,set()).add(item['seed'])
                entries.append(item)
                if n%64==0:print(f'EXACT REPLAY {n}/{len(paths)} verified',flush=True)
        reused={k:sorted(v) for k,v in layouts.items() if len(v)>1}
        assert not reused, 'Cross-seed initial layouts reused'
        assert len(entries)==prereg['expected_games']['unique_total']==3584
        entries.sort(key=lambda x:(x['key'],x['style'],x['seed'],x['seat']))
        write_json(root/'match_audit.json',dict(completed=True,exact_replays_verified=len(entries),unique_games=len(entries),
            layout_audit=dict(distinct_start_layouts=len(layouts),cross_seed_reused_start_layouts=0),
            signatures=signatures,trace_audit=entries,default_checkpoint_unchanged=True,seconds=time.time()-started))
        print('ALL 3584 FULL GAMES EXACTLY REPLAYED',flush=True)


if __name__=='__main__':main()
