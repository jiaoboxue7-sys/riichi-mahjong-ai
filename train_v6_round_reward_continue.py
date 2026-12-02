"""V6 PPO against fixed Mortal or a frozen mixed opponent pool.

Only the learner is trained. Resume restores update-boundary state; importing this
module never starts training. Full logs contain private information for audit.
"""
import argparse
from train_v6_value_stage4 import sha, atomic_json, opponent_assignment, save_state, restore_state
from train_round_rank import FEATURES, predictor, boundary
from v6_round_reward_update import value_update
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS
from mortal_bridge import MortalBridge
from play_match import match_result, replay_match
from train_v6_rl import RANK_REWARD, dist_for
from v6_value_update import PublicValue
from v6_public_context import encode_public
from v6_public_policy import PublicContextAgent, load_public_checkpoint, save_public_checkpoint

ROOT = Path(__file__).resolve().parent
START = ROOT / 'rl_runs/v6_mixed_next400/update_0025.pth'
PARENT = ROOT / 'rl_runs/v6_round_reward_trial160/latest_state.pt'
POOL = {'mortal': ROOT / 'external_models/mortal/mortal.pth',
        'baseline_v6': ROOT / 'v6_20261030/frozen_public_5000_20261102/reference_epoch17.pth',
        'historical_v6': ROOT / 'rl_runs/v6_mortal_next80/update_0020.pth'}


RANK_MODEL = ROOT / 'rl_runs/round_rank_v1/best.pt'


def load_predictor():
    saved = torch.load(RANK_MODEL, map_location='cpu', weights_only=True)
    if saved['features'] != FEATURES:
        raise ValueError('Unexpected round feature schema')
    net = predictor().eval()
    net.load_state_dict(saved['state_dict'])
    return net.requires_grad_(False)


@torch.inference_mode()
def boundary_rewards(net, starts, seat, terminal):
    features = torch.tensor([boundary(event, seat)[0] for event in starts])
    estimates = (net(features).softmax(1) @ torch.tensor(RANK_REWARD)).tolist()
    ends = estimates[1:] + [terminal]
    deltas = [end - start for start, end in zip(estimates, ends)]
    if not np.isclose(sum(deltas), terminal - estimates[0]):
        raise ValueError('Round rewards do not reconcile with final rank')
    return estimates, ends, deltas


def rollout(model, device, seed, seat, names, frozen, trace_path, rank_model):
    game = MatchAdapter(seed)
    agents = {p: MortalBridge(p) if name == 'mortal' else frozen[name] for p, name in names.items()}
    record = dict(format_version=1, engine=f'riichienv=={ENGINE_VERSION}', mode='4p-red-half',
                  rule_flags=RULE_FLAGS, seed=seed, actions=[], completed=False,
                  learner_seat=seat, opponents=names, learner_decisions=[])
    trajectory = []
    decision_rounds = []
    starts = []
    log_cursor = 0
    while not game.env.done():
        if game.steps >= 20000: raise RuntimeError('Incomplete game: step limit')
        events = game.env.mjai_log
        starts.extend(e for e in events[log_cursor:] if e['type'] == 'start_kyoku')
        log_cursor = len(events)
        if not starts:
            raise RuntimeError('Decision before first round')
        views = game.views(); choices = {}
        for pid, view in views.items():
            if pid != seat:
                choices[pid] = agents[pid].choose(view, game.env.mjai_log) if names[pid] == 'mortal' else agents[pid].choose(view)
                continue
            encoded = encode_public(view)
            if len(encoded.indices) == 1:
                action_index = 0
                old_logp = 0.0
            else:
                with torch.inference_mode():
                    dist = dist_for(model, [encoded], device)
                    action = dist.sample(); action_index = int(action.item())
                    old_logp = float(dist.log_prob(action).item())
                decision_rounds.append(len(starts)-1)
                trajectory.append((encoded, action_index, old_logp))
            choices[pid] = encoded.indices[action_index]
            record['learner_decisions'].append(dict(step=game.steps, candidate_count=len(encoded.indices),
                selected_index=action_index, log_probability=old_logp,
                action_key=view.candidates[choices[pid]].key()))
        record['actions'].append({str(p): views[p].candidates[index].key() for p, index in choices.items()})
        game.step(choices)
    result = match_result(game)
    record.update(result=result, completed=True, mjai_events=game.env.mjai_log)
    terminal = RANK_REWARD[result['ranks'][seat] - 1]
    if len(starts) != result['rounds']:
        raise RuntimeError('Missing round boundaries')
    estimates, ends, deltas = boundary_rewards(rank_model, starts, seat, terminal)
    record.update(round_expected_reward=estimates, round_reward=deltas)
    atomic_json(trace_path, record)
    if replay_match(trace_path) != result: raise RuntimeError('Replay verification failed')
    return trajectory, result, terminal, [ends[i] for i in decision_rounds]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--resume',action='store_true')
    p.add_argument('--opponents',choices=['mixed','mortal'],default='mixed')
    p.add_argument('--updates',type=int,default=5); p.add_argument('--games-per-update',type=int,default=16)
    p.add_argument('--game-seed-base',type=int,default=910000000); p.add_argument('--seed',type=int,default=20261202)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    if a.updates<1 or a.games_per_update<2 or a.game_seed_base<0 or a.game_seed_base+a.updates*a.games_per_update-1>2**32-1:
        p.error('Invalid update, game or seed range')
    if a.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    if a.resume:
        if not (a.output/'latest_state.pt').is_file(): p.error('No committed state found to resume')
    else:
        a.output.mkdir(parents=True,exist_ok=False)
        (a.output/'traces').mkdir()
    torch.set_num_threads(1); torch.manual_seed(a.seed); random.seed(a.seed)
    rng=np.random.default_rng(a.seed)
    model,_=load_public_checkpoint(START); model.to(a.device).eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-6,weight_decay=0.)
    value_model=PublicValue().to(a.device)
    value_optimizer=torch.optim.AdamW(value_model.parameters(),lr=1e-4,weight_decay=0.)
    rank_model = load_predictor()
    frozen={k:PublicContextAgent(v) for k,v in POOL.items() if k!='mortal'} if a.opponents=='mixed' else {}
    sources=['train_v6_round_reward_continue.py','train_v6_round_reward.py','train_round_rank.py','v6_round_reward_update.py','train_v6_value_stage4.py','train_v6_value_stage3.py','train_v6_value_continue.py','train_v6_value.py','train_v6_guarded.py','v6_guarded_update.py','v6_value_update.py','train_v6_rl.py','mortal_bridge.py','env_adapter.py','v6_policy.py','v6_public_policy.py','v6_public_context.py','full_policy.py']
    manifest=dict(version=1,mode=a.opponents,updates=a.updates,games_per_update=a.games_per_update,
        game_seed_base=a.game_seed_base,seed=a.seed,device=a.device,engine=ENGINE_VERSION,rule_flags=RULE_FLAGS,
        start_sha256=sha(START),parent_state_sha256=sha(PARENT),rank_predictor_sha256=sha(RANK_MODEL),
        actor_target='50% terminal plus 50% next boundary expected rank reward; actual reward at terminal',pool_sha256={k:sha(v) for k,v in POOL.items()},
        code_sha256={name:sha(ROOT/name) for name in sources},torch_version=str(torch.__version__),numpy_version=np.__version__,
        schedule='per-seat deterministic seed; mixed probabilities mortal .50 baseline .25 historical .25',
        settings=dict(lr=2e-6,value_lr=1e-4,batch_size=32,epochs=1,target_kl=.01,kl_penalty=.1,reward=list(RANK_REWARD),value_target='undiscounted terminal rank',advantage='return minus pre-update value'),
        privacy='omniscient trace files are audit only; agents receive their own/public observations',
        limitation='experimental PPO, fixed pool; resume at completed update; deterministic outcomes depend on runtime')
    inherited_settings = manifest['settings'].copy()
    manifest['settings']['advantage'] = '0.5 * (terminal + next boundary) minus pre-update value'
    if a.resume:
        history=restore_state(a.output/'latest_state.pt',model,optimizer,value_model,value_optimizer,rng,manifest,a.device)
        atomic_json(a.output/'history.json',history)
        if history and history[-1]['metrics'].get('rejected'):
            raise RuntimeError('Previous update was rejected; investigate before starting another run')
        print(f'Resumed after {len(history)} updates',flush=True)
    else:
        parent=torch.load(PARENT,map_location='cpu',weights_only=True)
        previous=parent['manifest']
        if (parent['version'] != 2 or not parent['history'] or parent['history'][-1]['metrics'].get('rejected')
                or len(parent['history']) != previous['updates']):
            raise ValueError('Previous run was incomplete or rejected')
        for key in ('mode','games_per_update','device','engine','rule_flags','pool_sha256','torch_version','numpy_version'):
            if previous[key] != manifest[key]: raise ValueError('Parent run mismatch: '+key)
        if previous['settings'] != manifest['settings'] or previous['rank_predictor_sha256'] != manifest['rank_predictor_sha256']:
            raise ValueError('Unexpected parent PPO settings')
        for name, digest in previous['code_sha256'].items():
            if sha(ROOT/name) != digest: raise ValueError('Parent source changed: '+name)
        old_start=previous['game_seed_base']; old_end=old_start+previous['updates']*previous['games_per_update']
        if a.game_seed_base < old_end and a.game_seed_base+a.updates*a.games_per_update > old_start:
            raise ValueError('Game seed range overlaps parent run')
        restore_state(PARENT,model,optimizer,value_model,value_optimizer,rng,previous,a.device)
        print(f"Continuing from {PARENT} after {len(parent['history'])} completed updates",flush=True)
        history=[]; atomic_json(a.output/'manifest.json',manifest)
        save_state(a.output/'latest_state.pt',model,optimizer,value_model,value_optimizer,rng,history,manifest)
    for u in range(len(history),a.updates):
        trajectories=[]; games=[]
        for g in range(a.games_per_update):
            n=u*a.games_per_update+g; seat=n%4; seed=a.game_seed_base+n
            names=opponent_assignment(a.opponents,seed,seat)
            trace=a.output/'traces'/f'game_{n:06d}.json'
            traj,result,reward,ends=rollout(model,a.device,seed,seat,names,frozen,trace,rank_model)
            trajectories.append((traj,reward,ends))
            games.append(dict(seed=seed,seat=seat,rank=result['ranks'][seat],score=result['scores'][seat],
                              reward=reward,decisions=len(traj),opponents=names,trace=trace.name,replay_verified=True))
            print(f"update {u+1}/{a.updates} game {g+1}/{a.games_per_update} rank={games[-1]['rank']} score={games[-1]['score']} opponents={list(names.values())}",flush=True)
        metrics=value_update(model,optimizer,value_model,value_optimizer,trajectories,a.device,32,rng,.01)
        history.append(dict(update=u+1,games=games,metrics=metrics))
        save_public_checkpoint(model,a.output/f'update_{u+1:04d}.pth',rl_update=u+1,training_manifest=manifest)
        save_state(a.output/'latest_state.pt',model,optimizer,value_model,value_optimizer,rng,history,manifest)
        atomic_json(a.output/'history.json',history)
        print(f"update={u+1} mean_rank={np.mean([g['rank'] for g in games]):.3f} metrics={metrics}",flush=True)
        if metrics['rejected']:
            print('STOP: update was rejected and rolled back; investigate before resuming.',flush=True)
            break


if __name__=='__main__': main()
