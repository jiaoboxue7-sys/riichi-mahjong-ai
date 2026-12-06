"""Frozen pilot head-to-head with same-state E5 interventions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
from train_e1b_gate import e, verified, E1BPolicy, MixedPredictors, VERSION, CAL, E1B
from v6_public_policy import collate_public, load_public_checkpoint
from v6_public_context import encode_public
from e_policy import centered, CLIP

arena=e.arena
OUT=e.ROOT/'diagnostics/e45_frozen_u10_v1'
REF=e.ROOT/'diagnostics/e45_gate_20261204_134603/report.json'
SEEDS=[3700000000+i*104729 for i in range(128)]
FILES={arm:e.ROOT/'rl_runs'/f'{VERSION}_{arm}_2600000000'/'policy_0010.pt' for arm in ('E5','E4')}


class Frozen:
    def __init__(self, model, ref):
        self.model=model.eval().requires_grad_(False)
        self.stats=Counter()
        self.means={round(x['prior'][0],2):torch.tensor(x['mean']) for x in ref['phases']}

    @torch.inference_mode()
    def choose(self,view):
        s=encode_public(view)
        if len(s.indices)==1:
            return s.indices[0]
        batch=collate_public([s])
        z,w,scores,base=self.model.components(*batch)
        pick=int(z.argmax())
        if self.model.arm=='E5':
            p=self.model.prior(batch[1])[0]
            weights=torch.stack([w[0],p,self.means[round(float(p[0]),2)],torch.full_like(p,1/3)])
            delta=(centered(scores,batch[-1])[0]/self.model.scale).clamp(-CLIP,CLIP)
            correction=(delta[None]*weights[:,None]).sum(-1)
            choices=(base+correction).argmax(1).tolist()
            double=(base+2*correction).argmax(1).tolist()
            if choices[0]!=pick:
                raise ValueError('Fusion mismatch')
            kinds=[view.candidates[k].kind for k in s.indices]
            threat=any(v for i,v in enumerate(view.riichi_declared) if i!=view.player_id)
            self.stats['n']+=1
            self.stats['threat']+=int(threat)
            self.stats['beta_change']+=int(pick!=double[0])
            self.stats['type_change']+=int(kinds[pick]!=kinds[double[0]])
            self.stats['win_to_other']+=int(kinds[pick] in ('ron','tsumo') and kinds[double[0]] not in ('ron','tsumo'))
            for beta,actions in enumerate((choices,double),1):
                for j,name in enumerate(('prior','mean','equal'),1):
                    self.stats[f'b{beta}_{name}']+=int(actions[j]!=actions[0])
                self.stats[f'b{beta}_threat_mean']+=int(threat and actions[2]!=actions[0])
                self.stats[f'b{beta}_riichi']+=int(kinds[actions[0]]=='riichi')
        return s.indices[pick]


def init(ck,b,cal):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arena.TABLES=arena.REWARD_AB_TABLES
    ref=e.load(REF)
    for role,arm in [('candidate','E5'),('parent','E4')]:
        path=FILES[arm]
        saved=torch.load(path,map_location='cpu',weights_only=True)
        c=saved['config']
        if (c!=e.load(path.parent/'manifest.json') or saved['update']!=10 or c['arm']!=arm
            or c['scale']!=cal['scale'] or c['beta']!=1 or c['entry']!=e.sha(e.ROOT/'train_e1b_gate.py')
            or c['adapter']!=e.sha(e.ROOT/'e1b_policy.py') or c['calibration']!=e.sha(CAL)
            or c['e1b']!=e.sha(E1B/'best.pt') or c['e1']!=e.sha(e.E1/'best.pt') or ref['hashes'][arm]!=e.sha(path)):
            raise ValueError('Incompatible pilot checkpoint')
        base,_=load_public_checkpoint(e.pool.BASE)
        pred=MixedPredictors(base.width,ck['heads'],b['risk'],b['offset'])
        m=E1BPolicy(base,pred,arm,scale=c['scale'],beta=1.)
        for layer,key in [(m.base.actor,'actor'),(m.gate,'gate'),(m.anchor,'anchor')]:
            layer.load_state_dict(saved[key])
        arena.AGENTS[role]=Frozen(m,ref)
    arena.AGENTS.update(kobalab=e.pool.NodeOpponent('kobalab'),manue=e.pool.NodeOpponent('manue'),
                        phoenix=e.pool.PhoenixDiscard(),cautious=arena.CautiousAgent(),calling=arena.CallingAgent())


def run(i):
    seed=SEEDS[i]
    path=OUT/'blocks'/f'{seed}.json'
    if not path.exists():
        stats=arena.AGENTS['candidate'].stats
        stats.clear()
        games=[arena.play_match(i,seed,seat,OUT) for seat in range(4)]
        e.atomic_json(path,dict(games=games,stats=stats))
    data=e.load(path)
    if not all((OUT/g['trace']).is_file() for g in data['games']):
        raise ValueError('Missing trace')
    return data


def main():
    torch.set_num_threads(1)
    ck,b,cal=verified()
    arena.TABLES=arena.REWARD_AB_TABLES
    config=dict(seeds=SEEDS,files={k:e.sha(v) for k,v in FILES.items()},ref=e.sha(REF),script=e.sha(__file__),
                tables={k:list(v) for k,v in arena.TABLES.items()},candidate='E5',parent='E4',beta=1)
    e.prepare(OUT,config)
    for sub in ('blocks','traces'):
        (OUT/sub).mkdir(exist_ok=True)
    rows=[]; stats=Counter()
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(ck,b,cal)) as pool:
        for job in as_completed([pool.submit(run,i) for i in range(len(SEEDS))]):
            block=job.result()
            rows.extend(block['games'])
            stats.update(block['stats'])
            e.atomic_json(OUT/'progress.json',dict(games=len(rows),stats=stats))
            print(len(rows),flush=True)
    rows.sort(key=lambda r:(r['seed'],r['seat']))
    summary=arena.summary(rows,SEEDS)
    e.atomic_json(OUT/'report.json',dict(summary=summary,stats=stats,config=config,games=rows))
    print(summary['candidate_minus_parent'],stats)


if __name__=='__main__':
    main()
