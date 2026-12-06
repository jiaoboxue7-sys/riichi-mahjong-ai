"""Matched E6 pilots. Start from frozen E5 beta=2 u10. Checkpoint every update."""
import argparse
import json
import random
import shutil
import numpy as np
import torch
from evaluate_e45_beta2 import FILES, OUT, E1B, verified, e, MixedPredictors, load_public_checkpoint
from e6_credit import TacticalPolicy, credit_update, potentials
from v6_value_update import PublicValue
from v6_guarded_update import guarded_update
from v6_public_policy import PublicContextAgent
from evaluate_external_mortal import summarize

ARMS = ('dynamic', 'credit', 'terminal')
ROOT = e.ROOT/'rl_runs'/'e6_pilot_v1'
SEED = 2710000000
START = FILES['E5']


def config(arm, seed):
    return dict(arm=arm, seed=seed, start=e.sha(START), predictor=e.sha(e.pool.RANK_MODEL),
                engine=e.ENGINE_VERSION, batch=32, games=16, actor_lr=2e-6, gate_lr=.001,
                critic_lr=.0003, new_branch_temperature=.5, gamma=1., gae_lambda=.95,
                beta=2., kl_limit=.01, sources={f:e.sha(e.ROOT/f) for f in
                ('train_e6.py','e6_credit.py','expanded_rollout.py','v6_value_update.py',
                 'e1b_policy.py','train_e1b_gate_beta2.py','v6_guarded_update.py','train_e.py')})


def build(inputs, arm):
    ck, risk, cal = inputs
    saved = torch.load(START, map_location='cpu', weights_only=True)
    if (e.sha(START) != e.load(OUT/'manifest.json')['files']['E5'] or saved['update'] != 10
            or saved['config']['scale'] != cal['scale'] or saved['config']['beta'] != 2
            or saved['config']['e1b'] != e.sha(E1B/'best.pt')):
        raise ValueError('Unexpected parent')
    base, _ = load_public_checkpoint(e.pool.BASE)
    pred = MixedPredictors(base.width, ck['heads'], risk['risk'], risk['offset'])
    model = TacticalPolicy(base, pred, 'E5', scale=cal['scale'], beta=2., tactical=arm=='dynamic')
    for layer, key in ((model.base.actor,'actor'), (model.gate,'gate'), (model.anchor,'anchor')):
        layer.load_state_dict(saved[key])
    return model


def opponents():
    agents = {k: PublicContextAgent(e.FILES[k]) for k in ('baseline_v6','historical_v6','parent')}
    agents.update(v5=e.pool.FullPolicyAgent(checkpoint=e.pool.V5), phoenix=e.pool.PhoenixDiscard(),
                  kobalab=e.pool.NodeOpponent('kobalab'), manue=e.pool.NodeOpponent('manue'))
    return agents


def folder(arm, seed):
    return ROOT/f'{arm}_{seed}'


def run_update(inputs, arm, seed, u, frozen, predictor, device='cuda'):
    out, cfg = folder(arm, seed), config(arm, seed)
    e.prepare(out, cfg)
    (out/'traces').mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = build(inputs, arm).to(device)
    opt = torch.optim.AdamW([dict(params=model.base.actor.parameters(), lr=cfg['actor_lr']),
        dict(params=list(model.gate.parameters())+list(model.situation.parameters()), lr=cfg['gate_lr'])],
        weight_decay=0.)
    critic = PublicValue().to(device)
    vopt = torch.optim.AdamW(critic.parameters(), lr=cfg['critic_lr'], weight_decay=0.)
    latest = out/'latest.pt'
    history = []
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['config'] != cfg:
            raise ValueError('Checkpoint mismatch')
        history = state['history']
        e.atomic_json(out/'history.json', history)
        if len(history) >= u:
            return
        for module, key in ((model,'model'),(opt,'opt'),(critic,'critic'),(vopt,'vopt')):
            module.load_state_dict(state[key])
    if len(history) != u-1:
        raise ValueError('Missing previous update')
    batch, games = [], []
    for i in range(16*(u-1),16*u):
        s = seed+i
        random.seed(s)
        torch.manual_seed(s)
        table, seat, names = e.pool.opponent_table(i, s)
        path = out/'traces'/f'game_{i:06d}.json'
        traj, result, terminal, ends = e.rollout(model, device, s, seat, names, frozen, path, predictor)
        if not traj:
            raise ValueError('No learner decisions')
        if arm == 'terminal':
            batch.append((traj,terminal))
        else:
            batch.append((traj,terminal,potentials(e.load(path),ends,terminal)))
        games.append(dict(seed=s, seat=seat, table=table, rank=result['ranks'][seat],
                          score=result['scores'][seat], rounds=result['rounds'], wins=result['wins'][seat],
                          deal_ins=result['deal_in_rounds'][seat], replay_verified=True))
        e.atomic_json(out/'progress.json', dict(games=i+1, accepted_updates=u-1, last=games[-1]))
        print(arm, i+1, 'rank', games[-1]['rank'], 'score', games[-1]['score'], flush=True)
    rng = np.random.default_rng([seed,u-1])
    if arm == 'terminal':
        stats = guarded_update(model,opt,batch,device,32,1,rng,cfg['kl_limit'])
    else:
        stats = credit_update(model,opt,critic,vopt,batch,rng,device)
    if stats['rejected']:
        e.atomic_json(out/'rejection.json',dict(update=u,stats=stats))
        raise RuntimeError(f'{arm} update {u} rejected by KL guard')
    history.append(dict(update=u, games=games, stats=stats, summary=summarize(games)))
    json.dumps(history, allow_nan=False)
    state = dict(config=cfg, model=model.state_dict(), history=history)
    e.save(out/f'policy_{u:04d}.pt',dict(config=cfg,model=state['model'],update=u))
    e.save(latest, dict(**state, opt=opt.state_dict(),critic=critic.state_dict(),vopt=vopt.state_dict()))
    e.atomic_json(out/'history.json',history)
    summary = summarize([g for item in history for g in item['games']])
    e.atomic_json(out/'progress.json',dict(games=16*u,accepted_updates=u,summary=summary))
    print(arm, u, stats, summary, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--updates',type=int,choices=range(1,41),default=10)
    p.add_argument('--repeat',type=int,choices=(1,2,3),default=1)
    p.add_argument('--evaluate',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    seed = SEED+(args.repeat-1)*10000000
    ROOT.mkdir(exist_ok=True)
    status = ROOT/f'status_{seed}.json'
    try:
        if not torch.cuda.is_available() or not shutil.which('node'):
            raise RuntimeError('CUDA and Node required')
        inputs = verified()
        predictor, frozen = e.pool.load_predictor(), opponents()
        for u in range(1,args.updates+1):
            for arm in ARMS:
                e.atomic_json(status,dict(stage='training',arm=arm,update=u,target=args.updates))
                run_update(inputs,arm,seed,u,frozen,predictor)
        if args.evaluate:
            import subprocess, sys
            e.atomic_json(status,dict(stage='evaluation',update=args.updates))
            subprocess.run([sys.executable,'-u','-B',str(e.ROOT/'evaluate_e6.py'),
                            '--update',str(args.updates),'--repeat',str(args.repeat)],check=True)
        e.atomic_json(status,dict(stage='completed',updates=args.updates,evaluated=args.evaluate))
    except Exception as exc:
        e.atomic_json(status,dict(stage='failed',error=str(exc)))
        raise


if __name__ == '__main__':
    main()
