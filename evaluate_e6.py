"""Frozen matched comparisons. Resume only complete four-seat blocks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
from train_e6 import e, ROOT, SEED, build, config, folder, verified
from e_policy import EAgent
from env_adapter import MatchAdapter, Candidate
from e_preflight_iii import shape
from v6_public_policy import collate_public
from v6_public_context import encode_public

arena = e.arena
PAIRS = (('credit', 'terminal'), ('dynamic', 'credit'))


class Probe(EAgent):
    """Check the incremental contribution of the tactical branch on identical inputs."""
    def choose(self, view):
        pick = super().choose(view)
        if not self.model.tactical:
            return pick
        state = encode_public(view)
        if len(state.indices) < 2:
            return pick
        threat = any(flag for i, flag in enumerate(view.riichi_declared) if i != view.player_id)
        tags = ['all']
        if threat:
            tags.append('riichi')
        if view.round_wind == 1:
            lead = min(range(4), key=lambda p: (-view.scores[p], p)) == view.player_id
            tags.append('south_leading' if lead else 'south_chasing')
            if threat and lead:
                tags.append('south_leading_riichi')
        self.model.tactical = False
        try:
            other = super().choose(view)
        finally:
            self.model.tactical = True
        if threat and all(view.candidates[j].kind == 'discard' for j in state.indices):
            self.stats['riichi_pure_discards'] += 1
            if view.candidates[pick].key() != view.candidates[other].key():
                self.alternatives[self.stats['all_choices']-self.offset] = view.candidates[other].key()
        for tag in tags:
            self.stats[tag+'_choices'] += 1
            self.stats[tag+'_changes'] += int(view.candidates[pick].key() != view.candidates[other].key())
        return pick


def replay_changes(record, seat, alternatives):
    """Score both discards on the same hidden deal, only after play is finished."""
    totals = Counter()
    if not alternatives:
        return totals
    game = MatchAdapter(record['seed'])
    index = 0
    for saved in record['actions']:
        views = game.views()
        choices = {p:next(j for j,c in enumerate(v.candidates) if c.key()==saved[str(p)])
                   for p,v in views.items()}
        if seat in views:
            v = views[seat]
            state = encode_public(v)
            if len(state.indices)>1:
                if index in alternatives:
                    if len(views)!=1:
                        raise ValueError('Expected single-player discard')
                    tiles, _, actions, _ = collate_public([state])
                    def score(key):
                        j = next(j for j,k in enumerate(state.indices) if v.candidates[k].key()==key)
                        action = game.observations[seat].legal_actions()[state.indices[j]]
                        replies = game.env.clone().step({seat:action})
                        danger = any(Candidate.from_action(a).kind=='ron' for p,o in replies.items()
                                     if p!=seat for a in o.legal_actions())
                        return int(danger), shape(tiles[0],actions[0,j])
                    d,h = score(saved[str(seat)])
                    alt_d,alt_h = score(alternatives[index])
                    totals.update(changed_discards=1, avoided_legal_ron=int(d<alt_d),
                                  added_legal_ron=int(d>alt_d), worse_shanten=int(h>alt_h),
                                  better_shanten=int(h<alt_h))
                index += 1
        game.step(choices)
    if totals['changed_discards'] != len(alternatives) or game.env.mjai_log != record['mjai_events']:
        raise ValueError('Counterfactual replay mismatch')
    return totals


def initialize(pair, seed, update, hashes):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arena.TABLES = arena.REWARD_AB_TABLES
    inputs = verified()
    for role, arm in zip(arena.ARMS, pair, strict=True):
        path = folder(arm, seed)/f'policy_{update:04d}.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['config'] != config(arm,seed) or saved['update'] != update or e.sha(path) != hashes[arm]:
            raise ValueError('Unexpected E6 checkpoint')
        model = build(inputs, arm)
        model.load_state_dict(saved['model'])
        arena.AGENTS[role] = Probe(model.requires_grad_(False))
    arena.AGENTS.update(kobalab=e.pool.NodeOpponent('kobalab'), manue=e.pool.NodeOpponent('manue'),
                        phoenix=e.pool.PhoenixDiscard(), cautious=arena.CautiousAgent(),
                        calling=arena.CallingAgent())


def outcomes(events, seat, rank):
    result = Counter()
    saw_south = False
    for event in events:
        kind = event['type']
        if kind == 'start_kyoku':
            threat, lost = False, False
            if event['bakaze'] == 'S' and not saw_south:
                saw_south = True
                ordered = sorted(range(4), key=lambda p: (-event['scores'][p], p))
                if seat == ordered[0]:
                    result['south_leads'] += 1
                    result['kept_first'] += int(rank == 1)
                else:
                    result['south_chases'] += 1
                    result['took_first'] += int(rank == 1)
        elif kind == 'reach_accepted' and event['actor'] != seat:
            threat = True
        elif kind == 'hora' and threat and event['target'] == seat and event['actor'] != seat:
            lost = True
        elif kind == 'end_kyoku' and threat:
            result['opponent_riichi_rounds'] += 1
            result['deal_ins_after_riichi'] += int(lost)
    return result


def block(index, seed, out):
    path = out/'blocks'/f'{seed}.json'
    if path.exists():
        data = e.load(path)
        if len(data['games']) == 4 and all((out/g['trace']).is_file() for g in data['games']):
            return data
    probe = arena.AGENTS['candidate']
    probe.stats = Counter()
    rows = []
    totals = {role:Counter() for role in arena.ARMS}
    for seat in range(4):
        probe.offset = probe.stats['all_choices']
        probe.alternatives = {}
        row = arena.play_match(index,seed,seat,out)
        rows.append(row)
        record = e.load(out/row['trace'])
        probe.stats.update(replay_changes(record,seat,probe.alternatives))
        events = record['mjai_events']
        for role, info in row['players'].items():
            totals[role].update(outcomes(events,info['seat'],info['rank']))
    data = dict(games=rows, branch=probe.stats, situations=totals)
    e.atomic_json(path,data)
    return data


def evaluate(pair, repeat, update, workers):
    arena.TABLES = arena.REWARD_AB_TABLES
    seed = SEED + (repeat-1)*10000000
    seeds = [4000000000 + (repeat-1)*20000000 + 104729*i for i in range(128)]
    hashes = {arm:e.sha(folder(arm,seed)/f'policy_{update:04d}.pt') for arm in pair}
    out = ROOT/f'eval_{pair[0]}_vs_{pair[1]}_{seed}_u{update}'
    manifest = dict(candidate=pair[0], parent=pair[1], update=update, seeds=seeds, hashes=hashes,
                    script=e.sha(__file__), arena=e.sha(arena.__file__), train=config(pair[0],seed))
    e.prepare(out, manifest)
    for name in ('blocks','traces'):
        (out/name).mkdir(exist_ok=True)
    rows, changes = [], Counter()
    totals = {role:Counter() for role in arena.ARMS}
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=(pair,seed,update,hashes)) as pool:
        jobs = [pool.submit(block,i,s,out) for i,s in enumerate(seeds)]
        for job in as_completed(jobs):
            data = job.result()
            rows.extend(data['games'])
            changes.update(data['branch'])
            for role, stats in data['situations'].items():
                totals[role].update(stats)
            e.atomic_json(out/'progress.json',dict(games=len(rows),total=512))
            print(pair,len(rows),flush=True)
    rows.sort(key=lambda r: (r['seed'],r['seat']))
    summary = arena.summary(rows,seeds)
    e.atomic_json(out/'report.json',dict(config=manifest,summary=summary,branch=changes,
                                        situations=totals,games=rows))
    print(pair,summary['overall'],summary['candidate_minus_parent'],changes,totals,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--update',type=int,choices=range(1,41),default=10)
    p.add_argument('--repeat',type=int,choices=(1,2,3),default=1)
    p.add_argument('--workers',type=int,choices=range(1,5),default=3)
    args = p.parse_args()
    for pair in PAIRS:
        evaluate(pair,args.repeat,args.update,args.workers)
