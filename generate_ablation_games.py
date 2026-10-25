"""Parallel processes for independent matches; identical policies and conditions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import torch

from ablation_policy import AblationAgent, SPECS
from defensive_policy import DefensiveAgent
from env_adapter import ENGINE_VERSION, RULE_FLAGS
from evaluate_ablation import CODE, SEEDS, STYLES, sha, validate_old_cache
from match_agents import BaselineAgent
from play_match import run_match
from style_opponents import CallingAgent, CautiousAgent
from train_ablation import write_json

_AGENTS = {}
_FROZEN = None


def initialize(checkpoints):
    global _AGENTS, _FROZEN
    torch.set_num_threads(2)
    _FROZEN=DefensiveAgent(checkpoint='defensive_results/best.pth')
    _AGENTS={n:AblationAgent(checkpoint=p) for n,p in checkpoints.items()}


def play_one(job):
    name,style,seed,seat,path,signature=job
    opponents={p:(BaselineAgent() if style=='speed' else CautiousAgent() if style=='cautious'
                  else CallingAgent() if style=='calling' else _FROZEN) for p in range(4)}
    opponents[seat]=_AGENTS[name]
    record=run_match(seed,opponents,path)
    record['ablation_signature']=signature
    write_json(path,record)
    return name,style,seed,seat


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('ablation_results'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--groups',nargs='+',choices=list(SPECS),default=list(SPECS))
    args=parser.parse_args()
    if args.workers<1:parser.error('workers must be positive')
    root=args.directory;config=json.loads((root/'config.json').read_text(encoding='utf-8'))
    training=json.loads((root/'training_report.json').read_text(encoding='utf-8'))
    if not training['completed']:raise ValueError('Training must complete before final evaluation')
    validate_old_cache(); jobs=[]; checkpoints={}; complete=0; started=time.perf_counter()
    for name in args.groups:
        checkpoint=root/name/'last.pth';saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['epoch']!=config['epochs'] or saved['seed']!=config['seed'] or not saved['trained']:
            raise ValueError('Not the registered final checkpoint')
        checkpoints[name]=str(checkpoint)
        signature=dict(checkpoint_sha256=sha(checkpoint),baseline_sha256=sha('defensive_results/best.pth'),
            historical_event_sha256=sha('event_results/best.pth'),engine=ENGINE_VERSION,rules=RULE_FLAGS,
            seeds=SEEDS,styles=STYLES,seats=[0,1,2,3],code_sha256={n:sha(n) for n in CODE})
        folder=root/'match_traces'/name;folder.mkdir(parents=True,exist_ok=True)
        signaturepath=folder/'signature.json'
        if signaturepath.exists() and json.loads(signaturepath.read_text(encoding='utf-8'))!=signature:
            raise ValueError('Trace signature differs; refusing to mix experiments')
        write_json(signaturepath,signature)
        for style in STYLES:
            for seed in SEEDS:
                for seat in range(4):
                    path=folder/style/f'seed{seed}_seat{seat}.json'
                    if path.exists():
                        record=json.loads(path.read_text(encoding='utf-8'))
                        if not record.get('completed') or record.get('ablation_signature')!=signature:
                            raise ValueError('Existing trace is incomplete or from another configuration')
                        complete+=1; continue
                    jobs.append((name,style,seed,seat,str(path),signature))
    print(f'GENERATING {len(jobs)} games, cached={complete}, workers={args.workers}',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(checkpoints,)) as pool:
        futures=[pool.submit(play_one,job) for job in jobs]
        for future in as_completed(futures):
            name,style,seed,seat=future.result();complete+=1
            if complete%4==0:print(f'{complete}/{len(args.groups)*128} generated; latest={name}/{style}/{seed}/seat{seat}',flush=True)
    write_json(root/'generation_report.json',dict(completed=True,generated=len(jobs),cached=complete-len(jobs),
        workers=args.workers,torch_threads_per_worker=2,elapsed_seconds=time.perf_counter()-started,
        generator_sha256=sha('generate_ablation_games.py'),exact_replays='Performed separately by evaluate_ablation.py'))
    print('GENERATION COMPLETE',flush=True)


if __name__=='__main__':main()
