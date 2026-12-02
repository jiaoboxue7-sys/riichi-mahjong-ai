"""V6 PPO against fixed Mortal or a frozen mixed opponent pool.

Only the learner is trained. Resume restores update-boundary state; importing this
module never starts training. Full logs contain private information for audit.
"""
import argparse
import hashlib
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
from v6_value_update import PublicValue, value_update
from v6_public_context import encode_public
from v6_public_policy import PublicContextAgent, load_public_checkpoint, save_public_checkpoint

ROOT = Path(__file__).resolve().parent
START = ROOT / 'rl_runs/v6_mixed_next400/update_0025.pth'
PARENT = ROOT / 'rl_runs/v6_value_stage3_160/latest_state.pt'
POOL = {'mortal': ROOT / 'external_models/mortal/mortal.pth',
        'baseline_v6': ROOT / 'v6_20261030/frozen_public_5000_20261102/reference_epoch17.pth',
        'historical_v6': ROOT / 'rl_runs/v6_mortal_next80/update_0020.pth'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path); temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf8')
    os.replace(temp, path)


def opponent_assignment(mode, seed, learner):
    """Independent deterministic schedule; four seeds rotate learner seats."""
    if mode not in ('mixed', 'mortal') or learner not in range(4):
        raise ValueError('Invalid opponent mode or seat')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261202]))
    names = ['mortal', 'baseline_v6', 'historical_v6']
    return {p: ('mortal' if mode == 'mortal' else names[int(rng.choice(3, p=[.5, .25, .25]))])
            for p in range(4) if p != learner}


def rollout(model, device, seed, seat, names, frozen, trace_path):
    game = MatchAdapter(seed)
    agents = {p: MortalBridge(p) if name == 'mortal' else frozen[name] for p, name in names.items()}
    record = dict(format_version=1, engine=f'riichienv=={ENGINE_VERSION}', mode='4p-red-half',
                  rule_flags=RULE_FLAGS, seed=seed, actions=[], completed=False,
                  learner_seat=seat, opponents=names, learner_decisions=[])
    trajectory = []
    while not game.env.done():
        if game.steps >= 20000: raise RuntimeError('Incomplete game: step limit')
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
                trajectory.append((encoded, action_index, old_logp))
            choices[pid] = encoded.indices[action_index]
            record['learner_decisions'].append(dict(step=game.steps, candidate_count=len(encoded.indices),
                selected_index=action_index, log_probability=old_logp,
                action_key=view.candidates[choices[pid]].key()))
        record['actions'].append({str(p): views[p].candidates[index].key() for p, index in choices.items()})
        game.step(choices)
    result = match_result(game)
    record.update(result=result, completed=True, mjai_events=game.env.mjai_log)
    atomic_json(trace_path, record)
    if replay_match(trace_path) != result: raise RuntimeError('Replay verification failed')
    return trajectory, result, RANK_REWARD[result['ranks'][seat] - 1]


def save_state(path, model, optimizer, value_model, value_optimizer, rng, history, manifest):
    state = dict(version=2, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 value_model=value_model.state_dict(), value_optimizer=value_optimizer.state_dict(),
                 numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 python_rng=random.getstate(), history=history, manifest=manifest)
    tmp = Path(str(path) + '.tmp')
    torch.save(state, tmp); os.replace(tmp, path)


def restore_state(path, model, optimizer, value_model, value_optimizer, rng, manifest, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['version'] != 2 or state['manifest'] != manifest:
        raise ValueError('Resume settings, source hashes or runtime differ from saved run')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    value_model.load_state_dict(state['value_model'], strict=True)
    value_optimizer.load_state_dict(state['value_optimizer'])
    rng.bit_generator.state = state['numpy_rng']
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        if not torch.cuda.is_available() or len(state['cuda_rng']) != torch.cuda.device_count():
            raise ValueError('CUDA device availability or count differs')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    random.setstate(state['python_rng'])
    return state['history']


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
    frozen={k:PublicContextAgent(v) for k,v in POOL.items() if k!='mortal'} if a.opponents=='mixed' else {}
    sources=['train_v6_value_stage4.py','train_v6_value_stage3.py','train_v6_value_continue.py','train_v6_value.py','train_v6_guarded.py','v6_guarded_update.py','v6_value_update.py','train_v6_rl.py','mortal_bridge.py','env_adapter.py','v6_policy.py','v6_public_policy.py','v6_public_context.py','full_policy.py']
    manifest=dict(version=1,mode=a.opponents,updates=a.updates,games_per_update=a.games_per_update,
        game_seed_base=a.game_seed_base,seed=a.seed,device=a.device,engine=ENGINE_VERSION,rule_flags=RULE_FLAGS,
        start_sha256=sha(START),parent_state_sha256=sha(PARENT),pool_sha256={k:sha(v) for k,v in POOL.items()},
        code_sha256={name:sha(ROOT/name) for name in sources},torch_version=str(torch.__version__),numpy_version=np.__version__,
        schedule='per-seat deterministic seed; mixed probabilities mortal .50 baseline .25 historical .25',
        settings=dict(lr=2e-6,value_lr=1e-4,batch_size=32,epochs=1,target_kl=.01,kl_penalty=.1,reward=list(RANK_REWARD),value_target='undiscounted terminal rank',advantage='return minus pre-update value'),
        privacy='omniscient trace files are audit only; agents receive their own/public observations',
        limitation='experimental PPO, fixed pool; resume at completed update; deterministic outcomes depend on runtime')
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
        for key in ('mode','games_per_update','device','engine','rule_flags','pool_sha256','torch_version','numpy_version','settings'):
            if previous[key] != manifest[key]: raise ValueError('Parent run mismatch: '+key)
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
            traj,result,reward=rollout(model,a.device,seed,seat,names,frozen,trace)
            trajectories.append((traj,reward))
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
