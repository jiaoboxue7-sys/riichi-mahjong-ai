"""Post-hoc event-ledger analysis of existing matches only; no new games/training."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = {'defensive': ROOT/'v5_vs_v4B_20261023_053621_128',
        'v4_opponents': ROOT/'v5_vs_v4B_opponents_20261023_055908_266'}
OUT = ROOT/'diagnostics/v5_opponent_reversal_20261023'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tile_kind(tile):
    return tile.replace('r', '')


def rank(scores, seat):
    return sorted(range(4), key=lambda p: (-scores[p], p)).index(seat)+1


def parse_trace(record, seat, path=''):
    if not record.get('completed') or not record['result'].get('completed'):
        raise ValueError('Incomplete match')
    result = record['result']
    row = Counter(seed=record['seed'], seat=seat, matches=1, rank=result['ranks'][seat],
                  score=result['scores'][seat], first=int(result['ranks'][seat]==1),
                  last=int(result['ranks'][seat]==4))
    rounds = []
    current = None
    for event_index, e in enumerate(record['mjai_events']):
        kind = e['type']
        if kind == 'start_kyoku':
            if current is not None:
                current['end_scores'] = e['scores']
                rounds.append(current)
            current = dict(index=len(rounds), start_event=event_index, bakaze=e['bakaze'],
                           kyoku=e['kyoku'], honba=e['honba'], oya=e['oya'],
                           start_scores=e['scores'], reached=set(), rivers=[set() for _ in range(4)],
                           discards=[0]*4, opened=set(), wins=[], losses=[],
                           riichi_turns={}, win_turns=[], opp_reach_dealin=False,
                           own_reach_dealin=False, focal_win=False, dealin=False,
                           ledger=Counter(), events=[])
        if current is None:
            continue
        current['events'].append((event_index, e))
        if kind == 'reach_accepted':
            actor=e['actor']; current['reached'].add(actor)
            current['riichi_turns'][actor] = current['discards'][actor]
            if actor == seat:
                row['riichi_rounds']+=1
                current['ledger']['riichi_stakes']-=1000
            else:
                row['opponent_riichis']+=1
        elif kind in ('chi','pon','daiminkan','kakan'):
            current['opened'].add(e['actor'])
            row['calls' if e['actor']==seat else 'opponent_calls']+=1
        elif kind == 'dahai':
            actor=e['actor']; q=tile_kind(e['pai'])
            if actor==seat:
                threats=current['reached']-{seat}
                if threats:
                    category='locked' if seat in current['reached'] else 'unlocked'
                    row[category+'_threat_discards']+=1
                    if not all(q in current['rivers'][p] for p in threats):
                        row[category+'_non_genbutsu_discards']+=1
            current['discards'][actor]+=1
            current['rivers'][actor].add(q)
        elif kind == 'hora':
            actor,target=e['actor'],e['target']; delta=e['deltas'][seat]
            current['win_turns'].append((actor,current['discards'][actor]+1))
            row['opponent_wins' if actor!=seat else 'wins']+=1
            if actor == seat:
                current['focal_win']=True
                current['ledger']['win_receipts']+=delta
                row['win_turn_sum']+=current['discards'][actor]+1
                row['riichi_wins']+=int(seat in current['reached'])
                row['open_wins']+=int(seat in current['opened'])
                style='riichi' if seat in current['reached'] else ('open' if seat in current['opened'] else 'closed_other')
                row[style+'_win_receipts']+=delta
                row['tsumo_wins']+=int(actor==target)
                row['wins_with_opp_riichi']+=int(bool(current['reached']-{seat}))
                current['wins'].append(dict(event=event_index, receipt=delta, riichi=seat in current['reached'],
                                            open=seat in current['opened'], tsumo=actor==target))
            elif target == seat:
                current['dealin']=True
                current['own_reach_dealin']|=seat in current['reached']
                current['opp_reach_dealin']|=actor in current['reached']
                current['ledger']['ron_losses']+=delta
                style='riichi' if seat in current['reached'] else ('open' if seat in current['opened'] else 'closed_other')
                row[style+'_ron_losses']+=delta
                row['dealin_events']+=1
                row['dealin_to_open_events']+=int(actor in current['opened'])
                row['dealin_to_riichi_events']+=int(actor in current['reached'])
                current['losses'].append(dict(event=event_index, paid=-delta, winner=actor,
                    winner_riichi=actor in current['reached'], self_riichi=seat in current['reached'],
                    winner_open=actor in current['opened']))
            elif actor == target:
                current['ledger']['tsumo_losses']+=delta
                row['opponent_tsumo_events']+=1
            else:
                current['ledger']['other_hora_delta']+=delta
            if actor!=seat:
                row['opponent_win_turn_sum']+=current['discards'][actor]+1
                row['opponent_open_wins']+=int(actor in current['opened'])
        elif kind=='ryukyoku':
            current['ledger']['draw_delta']+=e['deltas'][seat]
            row['draw_rounds']+=1
    if current is None:
        raise ValueError('No rounds')
    current['end_scores']=result['scores']
    rounds.append(current)
    cases=[]
    for hand in rounds:
        row['rounds']+=1
        row['dealin_rounds']+=int(hand['dealin'])
        row['open_rounds']+=int(seat in hand['opened'])
        row['opponent_open_rounds']+=len(hand['opened']-{seat})
        row['opponent_riichi_rounds']+=int(bool(hand['reached']-{seat}))
        row['own_riichi_dealin_rounds']+=int(hand['own_reach_dealin'])
        row['opp_riichi_dealin_rounds']+=int(hand['opp_reach_dealin'])
        row['opponent_riichi_win_rounds']+=int(hand['focal_win'] and bool(hand['reached']-{seat}))
        row['riichi_turn_sum']+=hand['riichi_turns'].get(seat,0)
        actual=hand['end_scores'][seat]-hand['start_scores'][seat]
        residual=actual-sum(hand['ledger'].values())
        # Draw deltas in these engine logs can already include the riichi stake.
        # Derive draw settlement from actual adjacent score snapshots instead.
        if any(e['type']=='ryukyoku' for _,e in hand['events']):
            row['draw_log_correction']+=residual
            hand['ledger']['draw_delta']+=residual
            residual=0
        if residual and hand['index']!=len(rounds)-1:
            raise ValueError(f'Nonterminal point ledger discrepancy: {path} round {hand["index"]}: {residual}')
        hand['ledger']['terminal_remainder']=residual
        row.update(hand['ledger'])
        for loss in hand['losses']:
            cases.append(dict(path=str(path),seed=record['seed'],seat=seat,round_index=hand['index'],
                bakaze=hand['bakaze'],kyoku=hand['kyoku'],honba=hand['honba'],
                start_scores=hand['start_scores'],end_scores=hand['end_scores'],
                final_rank=result['ranks'][seat],final_score=result['scores'][seat],**loss))
    row['final_round_start_rank']=rank(rounds[-1]['start_scores'],seat)
    row['final_round_rank_change']=row['rank']-row['final_round_start_rank']
    row['final_round_entered_last']=int(row['rank']==4 and row['final_round_start_rank']!=4)
    row['final_round_lost_first']=int(row['rank']!=1 and row['final_round_start_rank']==1)
    row['final_round_net']=rounds[-1]['end_scores'][seat]-rounds[-1]['start_scores'][seat]
    ledger_fields=('win_receipts','ron_losses','tsumo_losses','draw_delta','riichi_stakes','other_hora_delta','terminal_remainder')
    if sum(row[k] for k in ledger_fields)!=row['score']-25000:
        raise ValueError('Match point ledger does not reconcile')
    if row['rounds']!=result['rounds'] or row['wins']!=result['wins'][seat] or row['dealin_rounds']!=result['deal_in_rounds'][seat]:
        raise ValueError('Event/result statistics mismatch')
    return dict(row),cases


METRICS={
    'mean_rank':('rank','matches'), 'mean_score':('score','matches'),
    'first_rate':('first','matches'),'last_rate':('last','matches'),
    'win_rate':('wins','rounds'),'dealin_rate':('dealin_rounds','rounds'),
    'riichi_rate':('riichi_rounds','rounds'),'open_rate':('open_rounds','rounds'),
    'riichi_win_rate':('riichi_wins','riichi_rounds'),
    'post_riichi_dealin_rate':('own_riichi_dealin_rounds','riichi_rounds'),
    'opp_riichi_dealin_rate':('opp_riichi_dealin_rounds','rounds'),
    'dealin_to_open_rate':('dealin_to_open_events','rounds'),
    'unlocked_non_genbutsu_rate':('unlocked_non_genbutsu_discards','unlocked_threat_discards'),
    'locked_non_genbutsu_rate':('locked_non_genbutsu_discards','locked_threat_discards'),
    'mean_win_receipt':('win_receipts','wins'),
    'mean_ron_loss_signed':('ron_losses','dealin_rounds'),
    'mean_riichi_turn':('riichi_turn_sum','riichi_rounds'),
    'mean_win_turn':('win_turn_sum','wins'),
    'opponent_riichi_rate':('opponent_riichis','rounds'),
    'opponent_open_players_per_round':('opponent_open_rounds','rounds'),
    'opponent_win_turn':('opponent_win_turn_sum','opponent_wins'),
    'opponent_open_win_fraction':('opponent_open_wins','opponent_wins'),
    'final_round_entered_last_rate':('final_round_entered_last','matches'),
    'open_win_rate':('open_wins','rounds'),
    'open_win_success':('open_wins','open_rounds'),
    'mean_open_win_receipt':('open_win_receipts','open_wins'),
    'mean_riichi_win_receipt':('riichi_win_receipts','riichi_wins'),
}
for key in ('win_receipts','ron_losses','tsumo_losses','draw_delta','riichi_stakes','other_hora_delta','terminal_remainder'):
    METRICS[key+'_per_match']=(key,'matches')
for key in ('riichi_win_receipts','open_win_receipts','closed_other_win_receipts',
            'riichi_ron_losses','open_ron_losses','closed_other_ron_losses'):
    METRICS[key+'_per_match']=(key,'matches')


def summarize(rows):
    totals=Counter()
    for row in rows:totals.update({k:v for k,v in row.items() if k not in ('seed','seat')})
    return dict(totals=dict(totals),metrics={m:totals[n]/totals[d] if totals[d] else None for m,(n,d) in METRICS.items()})


def paired(rows5,rows4,seeds):
    expected={(s,p) for s in seeds for p in range(4)}
    if any(len(rows)!=len(expected) or {(r['seed'],r['seat']) for r in rows}!=expected for rows in (rows5,rows4)):
        raise ValueError('Invalid pairing')
    arrays=[]
    for rows in (rows5,rows4):
        arrays.append({m:np.array([[sum(r.get(n,0) for r in rows if r['seed']==s),
                                   sum(r.get(d,0) for r in rows if r['seed']==s)] for s in seeds],dtype=float)
                       for m,(n,d) in METRICS.items()})
    ids=np.random.default_rng(20261023).integers(0,len(seeds),(10000,len(seeds)))
    result={}
    for metric in METRICS:
        a,b=arrays[0][metric],arrays[1][metric]
        if min(a[:,1].sum(),b[:,1].sum())<=0:continue
        x,y=a[ids].sum(1),b[ids].sum(1)
        if np.any(x[:,1]==0) or np.any(y[:,1]==0):continue
        samples=x[:,0]/x[:,1]-y[:,0]/y[:,1]
        result[metric]=dict(difference=float(a[:,0].sum()/a[:,1].sum()-b[:,0].sum()/b[:,1].sum()),
                            ci95=np.quantile(samples,[.025,.975]).tolist())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'analysis.json').exists():raise ValueError('Analysis output already exists')
    evidence={};output={};all_cases=[]
    for cohort,folder in RUNS.items():
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        manifest=report['manifest'];rows={}
        for name,cp in manifest['checkpoints'].items():
            if sha(cp['path'])!=cp['sha256']:raise ValueError('Checkpoint hash mismatch')
        evidence[cohort]=dict(report_sha256=sha(folder/'report.json'),checkpoints=manifest['checkpoints'],
                              seeds=manifest['seeds'],trace_sha256={})
        for arm in ('v4_B','v5'):
            rows[arm]=[]
            for seed in manifest['seeds']:
                for seat in range(4):
                    path=folder/'traces'/arm/f'seed{seed}_seat{seat}.json'
                    record=json.loads(path.read_text(encoding='utf-8'))
                    row,cases=parse_trace(record,seat,path)
                    rows[arm].append(row)
                    all_cases.extend(dict(cohort=cohort,arm=arm,**case) for case in cases)
                    evidence[cohort]['trace_sha256'][str(path)]=sha(path)
            expected=report['reports'][arm]
            actual=summarize(rows[arm])['metrics']
            for k in ('mean_rank','mean_score','win_rate'):
                if abs(actual[k]-expected[k])>1e-10:raise ValueError('Report mismatch')
            print(cohort,arm,'256 traces parsed; event ledger reconciled',flush=True)
        output[cohort]=dict(groups={arm:summarize(rs) for arm,rs in rows.items()},
                            paired_v5_minus_v4B=paired(rows['v5'],rows['v4_B'],manifest['seeds']),rows=rows)
    if any(evidence['defensive']['checkpoints'][a]['sha256']!=evidence['v4_opponents']['checkpoints'][a]['sha256'] for a in ('v5','v4_B')):
        raise ValueError('Candidate checkpoints differ across cohorts')
    dump=lambda name,data:(out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    dump('analysis.json',output);dump('evidence.json',evidence);dump('dealin_cases.json',all_cases)
    for cohort,data in output.items():
        print('\n',cohort)
        for metric in METRICS:
            if metric not in data['paired_v5_minus_v4B']:continue
            print(metric,*(round(data['groups'][a]['metrics'][metric],5) if data['groups'][a]['metrics'][metric] is not None else None for a in ('v4_B','v5')),
                  data['paired_v5_minus_v4B'][metric])
    print('Saved',out,flush=True)


if __name__=='__main__':main()
