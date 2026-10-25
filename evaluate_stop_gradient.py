"""Four trained cells and two references on corrected spaced development seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time

import numpy as np
import torch

from ablation_policy import tensor_hash
from danger_calibration import sha
from defensive_policy import DefensiveAgent
from env_adapter import ENGINE_VERSION,RULE_FLAGS
from evaluate_ablation import STYLES,aggregate,trace_statistics
from evaluate_independent_calibration import audit_round_reuse
from match_agents import BaselineAgent
from play_match import run_match,replay_match
from stop_gradient_policy import StopGradientAgent,SPECS
from style_opponents import CallingAgent,CautiousAgent
from train_ablation import write_json

CODE=('evaluate_stop_gradient.py','stop_gradient_policy.py','ablation_policy.py','event_policy.py',
      'defensive_policy.py','full_policy.py','match_agents.py','style_opponents.py','env_adapter.py','play_match.py')
_AGENTS={};_FROZEN=None
METRICS=('mean_rank','mean_score','win_rate','deal_in_rate','last_rate')


def initialize(checkpoints):
    global _AGENTS,_FROZEN
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    _FROZEN=DefensiveAgent(checkpoint='defensive_results/best.pth')
    _AGENTS={g:StopGradientAgent(checkpoint=p) for g,p in checkpoints.items()}
    _AGENTS['defensive']=_FROZEN


def play_one(job):
    group,style,seed,seat,path,signature=job
    agents={p:(BaselineAgent() if style=='speed' else CautiousAgent() if style=='cautious'
              else CallingAgent() if style=='calling' else _FROZEN) for p in range(4)}
    agents[seat]=_AGENTS[group]
    record=run_match(seed,agents);record['stop_gradient_signature']=signature
    write_json(path,record)
    return group,style,seed,seat


def contrast(groups,coefficients,key,repeats=5000):
    """Paired multi-cell contrast; rate denominators stay group-specific."""
    chosen={g:groups[g] for g in coefficients}
    identities=[sorted((r['seed'],r['seat'],r['style']) for r in g['matches_detail']) for g in chosen.values()]
    if not identities or any(x!=identities[0] for x in identities):raise ValueError('Unmatched factorial cells')
    seeds=sorted(set(r[0] for r in identities[0]))
    ids=np.random.default_rng(17).integers(0,len(seeds),(repeats,len(seeds)))
    differences=np.zeros(repeats)
    for group,coefficient in coefficients.items():
        values=[]
        for seed in seeds:
            block=[r for r in chosen[group]['matches_detail'] if r['seed']==seed]
            if key in ('win_rate','deal_in_rate'):
                field='wins' if key=='win_rate' else 'deal_ins'
                values.append([sum(r[field] for r in block),sum(r['rounds'] for r in block)])
            else:
                values.append(np.mean([r['rank']==4 if key=='last_rate' else r['rank' if key=='mean_rank' else 'score'] for r in block]))
        values=np.array(values)
        if values.ndim==2:
            sampled=values[ids].sum(1);estimates=sampled[:,0]/sampled[:,1]
        else:estimates=values[ids].mean(1)
        differences+=coefficient*estimates
    return dict(difference=sum(coefficient*chosen[g][key] for g,coefficient in coefficients.items()),
        seed_cluster_95_interval=np.quantile(differences,[.025,.975]).tolist(),seed_clusters=len(seeds),
        bootstrap_repeats=repeats,training_seed_uncertainty_included=False)


def contrasts():
    result={
        'input_at_G0':dict(F1G0=1,F0G0=-1),
        'input_at_G1':dict(F1G1=1,F0G1=-1),
        'gradient_at_F0':dict(F0G1=1,F0G0=-1),
        'gradient_at_F1':dict(F1G1=1,F1G0=-1),
        'input_main_effect':dict(F1G0=.5,F0G0=-.5,F1G1=.5,F0G1=-.5),
        'gradient_main_effect':dict(F0G1=.5,F0G0=-.5,F1G1=.5,F1G0=-.5),
        'interaction':dict(F1G1=1,F0G1=-1,F1G0=-1,F0G0=1),
    }
    result.update({g+'-'+ref:{g:1,ref:-1} for g in SPECS for ref in ('B-raw','defensive')})
    return result


def cached_reference(config):
    report=json.loads(Path('calibration_results/independent_match_report.json').read_text(encoding='utf-8'))
    signature=report['signatures']['raw']
    if signature['seeds']!=config['evaluation_seeds'] or signature['styles']!=STYLES or signature['seats']!=list(range(4)):
        raise ValueError('B reference conditions differ')
    if signature['checkpoint_sha256']!=config['provider_checkpoint_sha256'] or signature['frozen_opponent_sha256']!=sha('defensive_results/best.pth'):
        raise ValueError('B reference model/opponent changed')
    if signature['engine']!=ENGINE_VERSION or signature['rules']!=RULE_FLAGS:raise ValueError('Reference rules differ')
    for name,value in signature['code_sha256'].items():
        if sha(name)!=value:raise ValueError('Reference code changed: '+name)
    return report,{(r['style'],r['seed'],r['seat']):r for r in report['trace_audit'] if r['mode']=='raw'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,default=Path('stop_gradient_results'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--groups',nargs='+',choices=[*SPECS,'defensive','B-raw'],default=[*SPECS,'defensive','B-raw'])
    p.add_argument('--generate-only',action='store_true',help='Stage complete cells while another cell is still training')
    args=p.parse_args();root=args.directory
    torch.set_num_threads(2)
    trainingpath=root/'training_report.json'
    if not trainingpath.exists():
        if not args.generate_only:p.error('All four trainings must complete before final evaluation')
        available=[root/'runs'/g/'training_report.json' for g in args.groups if g in SPECS]
        available=[path for path in available if path.exists()]
        if not available:p.error('No complete cell available for staging')
        trainingpath=available[0]
    training=json.loads(trainingpath.read_text(encoding='utf-8'))
    config=training['config'];assert training['completed'];reference,reference_paths=cached_reference(config)
    for source,value in config['code_sha256'].items():
        if sha(source)!=value:raise ValueError('Training source changed: '+source)
    checkpoints={};jobs=[];paths=[];signatures={};cached=0;started=time.time()
    for group in args.groups:
        checkpoint=Path('defensive_results/best.pth') if group=='defensive' else Path(config['provider_checkpoint']) if group=='B-raw' else root/group/'last.pth'
        if group in SPECS:
            if not checkpoint.exists():
                child=root/'runs'/group
                complete=json.loads((child/'training_report.json').read_text(encoding='utf-8'))
                assert complete['completed'] and complete['config']['seed']==config['seed'] and complete['config']['epochs']==config['epochs']
                checkpoint=child/group/'last.pth'
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert saved['epoch']==config['epochs'] and saved['seed']==config['seed'] and saved['trained']
            model=StopGradientAgent(checkpoint=checkpoint).model
            assert tensor_hash(model.base.state_dict())==config['base_parameter_hash']
            assert tensor_hash(model.provider.state_dict())==config['provider_parameter_hash']
            checkpoints[group]=str(checkpoint)
        signature=dict(group=group,checkpoint_sha256=sha(checkpoint),provider_sha256=config['provider_checkpoint_sha256'],
            frozen_opponent_sha256=sha('defensive_results/best.pth'),engine=ENGINE_VERSION,rules=RULE_FLAGS,
            seeds=config['evaluation_seeds'],styles=STYLES,seats=list(range(4)),
            preregistration_sha256=sha(root/'preregistration.json'),code_sha256={n:sha(n) for n in CODE})
        signatures[group]=signature;folder=root/'match_traces'/group;sigpath=folder/'signature.json'
        if sigpath.exists():assert json.loads(sigpath.read_text(encoding='utf-8'))==signature
        write_json(sigpath,signature)
        for style in STYLES:
            for seed in config['evaluation_seeds']:
                for seat in range(4):
                    path=Path(reference_paths[style,seed,seat]['path']) if group=='B-raw' else folder/style/f'seed{seed}_seat{seat}.json'
                    paths.append((group,style,seed,seat,path))
                    if path.exists():
                        record=json.loads(path.read_text(encoding='utf-8'));assert record['completed'] and record['seed']==seed
                        if group=='B-raw':assert sha(path)==reference_paths[style,seed,seat]['sha256']
                        else:assert record['stop_gradient_signature']==signature
                        cached+=1
                    elif group=='B-raw':raise ValueError('Missing registered B trace; no silent rerun')
                    else:jobs.append((group,style,seed,seat,str(path),signature))
    print(f'GENERATING {len(jobs)} games, cached={cached}',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(checkpoints,)) as pool:
        futures=[pool.submit(play_one,j) for j in jobs]
        for done,f in enumerate(as_completed(futures),1):
            latest=f.result()
            if done%8==0:print(f'{done}/{len(jobs)} games complete; latest={latest}',flush=True)
    if args.generate_only:
        write_json(root/'partial_generation_report.json',dict(completed=True,groups=args.groups,
            newly_generated=len(jobs),cached=cached,final_match_report_complete=False,elapsed_seconds=time.time()-started))
        print('REQUESTED COMPLETE-CELL GAME GENERATION FINISHED; FINAL REPLAYS PENDING',flush=True)
        return
    if set(args.groups)!={*SPECS,'defensive','B-raw'}:raise ValueError('Final factorial evaluation requires all four cells and both references')
    report=dict(completed=False,groups={},factorial_contrasts={},trace_audit=[],signatures=signatures,
        scope='one matched training seed; reused corrected spaced development seeds; exploratory paired intervals; no RL/calibration',
        main_metric='frozen_neural mean rank',confidence_intervals='5000 paired seed-block resamples; no multiplicity correction; excludes training seed variation')
    rows={};layouts=[]
    for n,(group,style,seed,seat,path) in enumerate(paths,1):
        record=json.loads(path.read_text(encoding='utf-8'));replay_match(path)
        rows.setdefault((group,style),[]).append(dict(style=style,**trace_statistics(record,seat)))
        layouts.append((seed,record['mjai_events']))
        report['trace_audit'].append(dict(group=group,style=style,seed=seed,seat=seat,path=str(path),sha256=sha(path)))
        if n%32==0:print(f'REPLAY {n}/{len(paths)} verified',flush=True)
    audit=audit_round_reuse(layouts)
    if audit['cross_seed_reused_start_layouts']:raise ValueError('Cross-seed starting layouts reused')
    for group in signatures:
        report['groups'][group]=dict(styles={s:aggregate(rows[group,s]) for s in STYLES},
            combined=aggregate([r for s in STYLES for r in rows[group,s]]))
    for style in [*STYLES,'combined']:
        groups={g:d['combined'] if style=='combined' else d['styles'][style] for g,d in report['groups'].items()}
        report['factorial_contrasts'][style]={name:{key:contrast(groups,coeff,key) for key in METRICS} for name,coeff in contrasts().items()}
    for style in STYLES:
        for key in METRICS:assert report['groups']['B-raw']['styles'][style][key]==reference['groups']['raw']['styles'][style][key]
    report.update(completed=True,exact_replays_verified=len(paths),layout_audit=audit,newly_generated=len(jobs),cached=cached,
                  elapsed_seconds=time.time()-started)
    write_json(root/'match_report.json',report)
    print('ALL GAMES AND REPLAYS COMPLETE',flush=True)


if __name__=='__main__':main()
