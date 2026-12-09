"""Same-checkpoint analysis of saved P0 games, with paired legal-ron labels."""
import random
import numpy as np
import torch
import evaluate_p0 as p
from diagnose_e45_stratified import sample
from env_adapter import Candidate, MatchAdapter
from v6_public_context import encode_public

ROOT = p.ROOT / 'diagnostics/p0_e5_dynamic_prior_6144_v1'
OUT = p.ROOT / 'diagnostics/p0_margins_v1'


def legal_ron(game, seat, index):
    action = game.observations[seat].legal_actions()[index]
    replies = game.env.clone().step({seat: action})
    return any(Candidate.from_action(a).kind == 'ron' for other, obs in replies.items()
               if other != seat for a in obs.legal_actions())


def inspect(trace, seat, model):
    game = MatchAdapter(trace['seed'])
    steps, states, positions = [], [], []
    for step, saved in enumerate(trace['actions']):
        views = game.views()
        choices = {pid: next(i for i, c in enumerate(v.candidates) if c.key() == saved[str(pid)])
                   for pid, v in views.items()}
        if seat in views:
            state = encode_public(views[seat])
            if len(state.indices) > 1:
                states.append(state)
                positions.append(step)
        steps.append(choices)
        game.step(choices)
    p.require(game.env.mjai_log == trace['mjai_events'], 'Replay mismatch')
    records, changes = [], {}
    for batch in p.f.batches(states):
        dynamic, _, scores, base = model.components(*batch)
        fixed = p.f.fuse(base, scores, batch[-1], model.prior(batch[1]), model.scale, model.beta)
        top = fixed.topk(2).values
        for i, (a, b) in enumerate(zip(fixed.argmax(1).tolist(), dynamic.argmax(1).tolist())):
            step = positions[len(records)]
            state = states[len(records)]
            p.require(state.indices[b] == steps[step][seat], 'Recorded choice mismatch')
            g = state.global_state
            points = np.rint(g[:4] * 50000).astype(int)
            row = dict(step=step, phase=int(g[12:16].argmax()*4 + g[32:36].argmax()),
                       gap=int(abs(points[0]-points[1:]).min()), threat=bool(g[5:8].any()),
                       margin=float(top[i,0]-top[i,1]), changed=a != b,
                       discard_pair=bool(state.actions[a,0] and state.actions[b,0]))
            if a != b:
                deficit = float(fixed[i,a]-fixed[i,b])
                lead = float(dynamic[i,b]-dynamic[i,a])
                row.update(deficit=deficit, lead=lead, relative_shift=deficit+lead)
                if row['discard_pair']:
                    changes[step] = row, state.indices[a], state.indices[b]
            records.append(row)
    if changes:
        game = MatchAdapter(trace['seed'])
        for step, choices in enumerate(steps):
            if step in changes:
                row, a, b = changes[step]
                p.require(set(choices) == {seat}, 'Unexpected simultaneous action')
                row.update(prior_ron=legal_ron(game, seat, a), dynamic_ron=legal_ron(game, seat, b))
            game.step(choices)
        p.require(game.env.mjai_log == trace['mjai_events'], 'Clone affected replay')
    return records


def summarize(rows):
    changed = [r for r in rows if r['changed']]
    paired = [r for r in changed if 'prior_ron' in r]
    def quantiles(data, key):
        return np.quantile([r[key] for r in data], [.1,.5,.9]).tolist() if data else None
    return dict(n=len(rows), flips=len(changed), margin=quantiles(rows,'margin'),
                flip_margin=quantiles(changed,'margin'), deficit=quantiles(changed,'deficit'),
                shift=quantiles(changed,'relative_shift'), paired=len(paired),
                avoided=sum(r['prior_ron'] and not r['dynamic_ron'] for r in paired),
                added=sum(r['dynamic_ron'] and not r['prior_ron'] for r in paired))


@torch.inference_mode()
def main():
    models, manifest = p.prepare(False)
    saved = p.e.load(ROOT/'manifest.json')
    p.require(saved['models'] == manifest['models'] and saved['jobs'] == manifest['jobs'], 'P0 mismatch')
    OUT.mkdir(exist_ok=True)
    rng = random.Random(20261207)
    result = {}
    for name, job in manifest['jobs'].items():
        folder = ROOT/name
        games = p.e.load(folder/'report.json')['games']
        selected = sample([r for r in games if r['decision_audit']], 1, rng, set())
        output = []
        for seed in sorted({r['seed'] for r in selected}):
            for row in p.cached(folder, seed):
                trace = p.e.load(folder/row['trace'])
                records = inspect(trace, row['players']['candidate']['seat'], models[job['candidate']])
                audit = row['decision_audit']['all']
                p.require(len(records)==audit['states'] and sum(r['changed'] for r in records)==audit.get('changed',0),
                          'P0 decision audit mismatch')
                output.append(dict(trace=row['trace'], table=row['table'], decisions=records))
        p.e.atomic_json(OUT/(name+'.json'), output)
        result[name] = output
        print(name, len(output), flush=True)
    report = dict(source=p.e.sha(ROOT/'manifest.json'), script=p.e.sha(__file__), quantiles=[.1,.5,.9])
    for code in 'AB':
        groups = {}
        for name, games in result.items():
            if name.startswith(code):
                for game in games:
                    for r in game['decisions']:
                        for tag in ('all',game['table'],'east' if r['phase']<4 else 'south' if r['phase']<8 else 'west+',
                                    'threat' if r['threat'] else 'quiet','close' if r['gap']<=4000 else 'far',
                                    'south4' if r['phase']==7 else 'other'):
                            groups.setdefault(tag,[]).append(r)
        report[code] = {k:summarize(v) for k,v in groups.items()}
        print(code,report[code]['all'])
    p.e.atomic_json(OUT/'summary.json',report)


if __name__ == '__main__':
    main()
