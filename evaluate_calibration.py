"""Two matched cohorts: cached development raw, and entirely fresh seed blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import torch

from danger_calibration import CalibrationAgent, sha
from defensive_policy import DefensiveAgent
from env_adapter import ENGINE_VERSION, RULE_FLAGS
from evaluate_ablation import aggregate, trace_statistics, STYLES
from match_agents import BaselineAgent
from play_match import run_match, replay_match
from style_opponents import CallingAgent, CautiousAgent
from train_ablation import write_json

MODES=('raw','platt','isotonic')
CODE=('evaluate_calibration.py','danger_calibration.py','ablation_policy.py','event_policy.py',
      'defensive_policy.py','full_policy.py','match_agents.py','style_opponents.py','env_adapter.py','play_match.py')
_AGENTS={}
_FROZEN=None


def initialize(checkpoint, root):
    global _AGENTS,_FROZEN
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    _FROZEN=DefensiveAgent(checkpoint='defensive_results/best.pth')
    _AGENTS={m:CalibrationAgent(checkpoint,m,None if m=='raw' else Path(root)/(m+'.json')) for m in MODES}


def play_one(job):
    cohort,mode,style,seed,seat,path,signature=job
    agents={p:(BaselineAgent() if style=='speed' else CautiousAgent() if style=='cautious'
              else CallingAgent() if style=='calling' else _FROZEN) for p in range(4)}
    agents[seat]=_AGENTS[mode]
    record=run_match(seed,agents)
    record['calibration_signature']=signature
    write_json(path,record)
    return cohort,mode,style,seed,seat


def paired_delta(a,b,key,repeats=5000):
    rowsa,rowsb=a['matches_detail'],b['matches_detail']
    identity=lambda r:(r['seed'],r['seat'],r['style'])
    if sorted(map(identity,rowsa))!=sorted(map(identity,rowsb)):
        raise ValueError('Bootstrap requires exactly matched seeds, seats and opponent styles')
    seeds=sorted(set(r['seed'] for r in rowsa))
    ids=np.random.default_rng(17).integers(0,len(seeds),(repeats,len(seeds)))
    def values(rows):
        result=[]
        for seed in seeds:
            block=[r for r in rows if r['seed']==seed]
            if key in ('win_rate','deal_in_rate'):
                field='wins' if key=='win_rate' else 'deal_ins'
                result.append([sum(r[field] for r in block),sum(r['rounds'] for r in block)])
            else:
                field='rank' if key=='mean_rank' else 'score'
                result.append(np.mean([r['rank']==4 if key=='last_rate' else r[field] for r in block]))
        return np.array(result)
    x,y=values(rowsa),values(rowsb)
    if x.ndim==2:
        xx,yy=x[ids].sum(1),y[ids].sum(1);delta=xx[:,0]/xx[:,1]-yy[:,0]/yy[:,1]
    else:delta=(x-y)[ids].mean(1)
    return dict(difference=a[key]-b[key],seed_cluster_95_interval=np.quantile(delta,[.025,.975]).tolist(),
                independent_seed_clusters=len(seeds),bootstrap_repeats=repeats)


def validate_historical(prereg):
    folder=Path('ablation_results/match_traces/B')
    sig=json.loads((folder/'signature.json').read_text(encoding='utf-8'))
    if sig['checkpoint_sha256']!=prereg['checkpoint_sha256'] or sig['seeds']!=prereg['old_seeds']:
        raise ValueError('Historical B checkpoint/seeds mismatch')
    if sig['engine']!=ENGINE_VERSION or sig['rules']!=RULE_FLAGS or sig['styles']!=STYLES or sig['seats']!=[0,1,2,3]:
        raise ValueError('Historical B conditions mismatch')
    if sig['baseline_sha256']!=sha('defensive_results/best.pth'):
        raise ValueError('Frozen opponent changed')
    for name,digest in sig['code_sha256'].items():
        if sha(name)!=digest:raise ValueError('Historical code changed: '+name)
    oldreport=json.loads(Path('ablation_results/match_report.json').read_text(encoding='utf-8'))['groups']['B']
    return sig,{str(Path(r['path'])):r['sha256'] for r in oldreport['trace_audit']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('calibration_results'))
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();root=args.directory
    if args.workers<1:parser.error('workers must be positive')
    torch.set_num_threads(2)
    prereg=json.loads((root/'preregistration.json').read_text(encoding='utf-8'))
    offline=json.loads((root/'offline_report.json').read_text(encoding='utf-8'))
    if not offline['completed'] or sha(prereg['checkpoint'])!=prereg['checkpoint_sha256']:
        raise ValueError('Offline fit must finish with the registered frozen checkpoint')
    for m,digest in offline['calibrator_sha256'].items():
        if sha(root/(m+'.json'))!=digest:raise ValueError('Calibrator changed after test evaluation')
    oldsig,oldhashes=validate_historical(prereg)
    signatures={};jobs=[];paths=[];started=time.time();cached=0
    for cohort,seeds in [('development',prereg['old_seeds']),('fresh',prereg['fresh_seeds'])]:
        for mode in MODES:
            signature=dict(cohort=cohort,mode=mode,checkpoint_sha256=prereg['checkpoint_sha256'],
                calibrator_sha256=None if mode=='raw' else offline['calibrator_sha256'][mode],
                frozen_opponent_sha256=sha('defensive_results/best.pth'),engine=ENGINE_VERSION,rules=RULE_FLAGS,
                seeds=seeds,seats=[0,1,2,3],styles=STYLES,preregistration_sha256=sha(root/'preregistration.json'),
                code_sha256={n:sha(n) for n in CODE})
            signatures[cohort+'/'+mode]=signature
            signaturepath=root/'match_traces'/cohort/mode/'signature.json'
            if signaturepath.exists() and json.loads(signaturepath.read_text(encoding='utf-8'))!=signature:
                raise ValueError('Saved match conditions differ')
            write_json(signaturepath,signature)
            for style in STYLES:
                for seed in seeds:
                    for seat in range(4):
                        historic=cohort=='development' and mode=='raw'
                        path=(Path('ablation_results/match_traces/B') if historic else root/'match_traces'/cohort/mode)/style/f'seed{seed}_seat{seat}.json'
                        paths.append((cohort,mode,style,seed,seat,path))
                        if path.exists():
                            record=json.loads(path.read_text(encoding='utf-8'))
                            if not record.get('completed') or record['seed']!=seed:raise ValueError('Invalid cached trace')
                            if historic:
                                if record.get('ablation_signature')!=oldsig or oldhashes.get(str(path))!=sha(path):
                                    raise ValueError('Historical B trace identity/hash mismatch')
                            elif record.get('calibration_signature')!=signature:raise ValueError('New trace signature mismatch')
                            cached+=1
                        elif historic:raise ValueError('Missing raw historical game; do not silently rerun')
                        else:jobs.append((cohort,mode,style,seed,seat,str(path),signature))
    print(f'GENERATING new={len(jobs)} cached={cached}; total records={len(paths)}',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(prereg['checkpoint'],str(root))) as pool:
        futures=[pool.submit(play_one,j) for j in jobs]
        for done,future in enumerate(as_completed(futures),1):
            item=future.result()
            if done%8==0:print(f'{done}/{len(jobs)} new games complete; latest={item}',flush=True)
    write_json(root/'generation_report.json',dict(completed=True,newly_generated=len(jobs),cached=cached,
        comparison_records=len(paths),workers=args.workers,torch_threads_per_worker=2,elapsed_seconds=time.time()-started))
    # Forced-action exact replay is an audit, not a second autonomous raw run.
    report=dict(completed=False,cohorts={},trace_audit=[],signatures=signatures,
        scope='two separate cohorts; old seeds diagnostic, fresh seeds independent confirmation; frozen network; no RL',
        confidence_intervals='paired seed-cluster bootstrap, exploratory, eight independent blocks per cohort')
    rows={}
    for index,(cohort,mode,style,seed,seat,path) in enumerate(paths,1):
        record=json.loads(path.read_text(encoding='utf-8'));replay_match(path)
        row=dict(style=style,**trace_statistics(record,seat))
        rows.setdefault((cohort,mode,style),[]).append(row)
        report['trace_audit'].append(dict(cohort=cohort,mode=mode,style=style,seed=seed,seat=seat,path=str(path),sha256=sha(path)))
        if index%32==0:print(f'REPLAY {index}/{len(paths)} verified',flush=True)
    for cohort in ('development','fresh'):
        groups={mode:dict(styles={style:aggregate(rows[cohort,mode,style]) for style in STYLES},
                          combined=aggregate([r for style in STYLES for r in rows[cohort,mode,style]])) for mode in MODES}
        comparisons={}
        for style in [*STYLES,'combined']:
            values={m:g['combined'] if style=='combined' else g['styles'][style] for m,g in groups.items()}
            comparisons[style]={m+'-raw':{k:paired_delta(values[m],values['raw'],k) for k in
                ('mean_rank','mean_score','win_rate','deal_in_rate','last_rate')} for m in MODES[1:]}
        report['cohorts'][cohort]=dict(groups=groups,comparisons=comparisons)
    oldgroup=json.loads(Path('ablation_results/match_report.json').read_text(encoding='utf-8'))['groups']['B']
    for style in STYLES:
        for k in ('mean_rank','mean_score','win_rate','deal_in_rate','last_rate'):
            assert report['cohorts']['development']['groups']['raw']['styles'][style][k]==oldgroup['styles'][style][k]
    report.update(completed=True,exact_replays_verified=len(paths),elapsed_seconds=time.time()-started,
                  checkpoint_sha256=sha(prereg['checkpoint']),calibrator_sha256=offline['calibrator_sha256'])
    write_json(root/'match_report.json',report)
    print('ALL MATCHES AND REPLAYS COMPLETE',flush=True)


if __name__=='__main__':main()
