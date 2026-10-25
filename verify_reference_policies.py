"""Re-execute cached reference games with current policies, not just forced moves."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path

import torch

from defensive_policy import DefensiveAgent
from evaluate_ablation import SEEDS,STYLES,sha,validate_old_cache
from event_policy import EventAgent
from match_agents import BaselineAgent
from play_match import run_match
from style_opponents import CautiousAgent,CallingAgent
from train_ablation import write_json

_BASE=None
_EVENT=None


def initialize():
    global _BASE,_EVENT
    torch.set_num_threads(2)
    _BASE=DefensiveAgent(checkpoint='defensive_results/best.pth')
    _EVENT=EventAgent(checkpoint='event_results/best.pth')


def verify(job):
    name,style,seed,seat=job
    source=Path('event_results/match_traces')/style/('current' if name=='baseline' else 'new')/f'seed{seed}_seat{seat}.json'
    cached=json.loads(source.read_text(encoding='utf-8'))
    opponents={p:(BaselineAgent() if style=='speed' else CautiousAgent() if style=='cautious'
                  else CallingAgent() if style=='calling' else _BASE) for p in range(4)}
    opponents[seat]=_BASE if name=='baseline' else _EVENT
    actual=run_match(seed,opponents)
    if actual['result']!=cached['result'] or actual['actions']!=cached['actions']:
        raise AssertionError(f'Reference policies no longer reproduce {source}')
    return dict(path=str(source),sha256=sha(source),policy_actions_and_terminal_result_identical=True)


def main():
    validate_old_cache()
    jobs=[(name,style,seed,seat) for name in ('baseline','C-old') for style in STYLES for seed in SEEDS for seat in range(4)]
    results=[]
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:
        for future in as_completed([pool.submit(verify,j) for j in jobs]):
            results.append(future.result())
            if len(results)%16==0:print('Reference policy re-execution',len(results),'/ 256',flush=True)
    write_json('ablation_results/reference_policy_reexecution.json',dict(completed=True,games=len(results),
        all_current_policy_actions_match_cached_games=True,traces=results,
        code_sha256={n:sha(n) for n in ('verify_reference_policies.py','full_policy.py','match_agents.py','defensive_policy.py','event_policy.py')}))
    print('REFERENCE POLICY RE-EXECUTION PASS',flush=True)


if __name__=='__main__':main()
