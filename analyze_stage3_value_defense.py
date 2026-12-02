import json, pathlib, collections, statistics, sys
import numpy as np, torch
from env_adapter import MatchAdapter
from play_match import match_result
from train_v6_rl import RANK_REWARD
from v6_public_context import encode_public
from v6_value_update import PublicValue, value_for
from riichienv.convert import tid_to_mjai

torch.set_num_threads(1)
d=pathlib.Path('diagnostics/v6_value_stage3_eval256')
report=json.loads((d/'report.json').read_text(encoding='utf8'))
state=torch.load('rl_runs/v6_value_stage3_160/latest_state.pt',map_location='cpu',weights_only=True)
net=PublicValue().eval(); net.load_state_dict(state['value_model'])
train=[]
for n in ('v6_value_trial80','v6_value_next80','v6_value_stage3_160'):
 for u in json.loads((pathlib.Path('rl_runs')/n/'history.json').read_text(encoding='utf8')):train.extend(g['reward'] for g in u['games'])
base=statistics.mean(train); counts=collections.Counter(); cases=[]; rows=[]
for number,row in enumerate(report['games'],1):
 seat=row['seat']; record=json.loads((d/f"v6_{row['seed']}_{seat}.json").read_text(encoding='utf8')); game=MatchAdapter(row['seed']); items=[]; pending=None; opened=set()
 for actions in record['actions']:
  views=game.views(); choices={pid:next(i for i,c in enumerate(v.candidates) if c.key()==actions[str(pid)]) for pid,v in views.items()}
  snapshot=None
  if seat in views:
   view=views[seat]; encoded=encode_public(view)
   if len(encoded.indices)>1:items.append(encoded)
   candidate=view.candidates[choices[seat]]
   if candidate.kind=='discard':
    threats=[p for p in range(4) if p!=seat and view.riichi_declared[p]]
    safe=[a for a in view.candidates if a.kind=='discard' and all(a.tile//4 in {t//4 for t in view.discards[p]} for p in threats)] if threats else []
    snapshot=dict(seed=row['seed'],seat=seat,tile=tid_to_mjai(candidate.tile),hand=[tid_to_mjai(t) for t in sorted(view.hand)],scores=list(view.scores),threats=threats,own_riichi=bool(view.riichi_declared[seat]),open_opponents=sorted(opened-{seat}),safe_tiles=sorted(set(tid_to_mjai(a.tile) for a in safe)),chosen_safe=any(a.tile==candidate.tile for a in safe))
    counts['discards']+=1
    if threats and not snapshot['own_riichi']:
     counts['discards_vs_riichi_unlocked']+=1
     if safe:
      counts['safe_available_decisions']+=1
      counts['safe_chosen_decisions']+=snapshot['chosen_safe']
  before=len(game.env.mjai_log);game.step(choices)
  for e in game.env.mjai_log[before:]:
   typ=e['type']; actor=e.get('actor')
   if typ=='start_kyoku':opened=set();pending=None
   if typ in ('chi','pon','daiminkan','kakan'):opened.add(actor)
   if actor==seat and typ in ('chi','pon','daiminkan','reach_accepted'):counts[typ]+=1
   if typ=='dahai' and actor==seat:pending=snapshot
   if typ=='hora' and e.get('target')==seat and actor!=seat:
    counts['deal_in_payments']+=1
    if pending is None: counts['unmatched']+=1;continue
    c=dict(pending,winner=actor,winner_riichi=actor in pending['threats'],winner_open=actor in opened,loss=-e['deltas'][seat]);cases.append(c)
    counts['winner_riichi']+=c['winner_riichi'];counts['winner_open']+=c['winner_open'];counts['winner_damaten_closed']+=not c['winner_riichi'] and not c['winner_open']
    counts['own_riichi_deal_in']+=c['own_riichi'];counts['any_riichi_threat']+=bool(c['threats'])
    if c['threats'] and not c['own_riichi']:
     counts['threat_unlocked_deal_in']+=1
     counts['threat_unlocked_safe_available']+=bool(c['safe_tiles'])
   if typ=='end_kyoku':pending=None
 if match_result(game)!=record['result']:raise RuntimeError('Replay mismatch')
 vals=[]
 with torch.inference_mode():
  for i in range(0,len(items),128): vals.extend(value_for(net,items[i:i+128],'cpu').tolist())
 y=RANK_REWARD[row['rank']-1];v=np.array(vals)
 if not len(v):raise ValueError('No decisions')
 rows.append(dict(seed=row['seed'],seat=seat,n=len(v),target=y,pred=float(v.mean()),mse=float(np.mean((v-y)**2)),zero=y*y,base=(base-y)**2))
 if number%32==0:print(f'Processed {number}/{len(report["games"])}',flush=True)
groups=collections.defaultdict(list)
for x in rows:groups[x['seed']].append(x['mse']-x['zero'])
deltas=np.array([np.mean(x) for x in groups.values()]);rng=np.random.default_rng(13); boots=rng.choice(deltas,(20000,len(deltas)),replace=True).mean(1)
out=dict(matches=len(rows),rounds=sum(r['rounds'] for r in report['games']),totals=dict(counts),cases=cases,value=dict(states=sum(r['n'] for r in rows),training_games=len(train),train_mean=base,mse=statistics.mean(r['mse'] for r in rows),zero_mse=statistics.mean(r['zero'] for r in rows),train_mean_mse=statistics.mean(r['base'] for r in rows),prediction_mean=statistics.mean(r['pred'] for r in rows),target_mean=statistics.mean(r['target'] for r in rows),mse_difference_vs_zero_ci95=np.quantile(boots,[.025,.975]).tolist(),by_game=rows),notes=['Equal weighting of games; bootstrap by seed.','Safe means tile appears in rivers of all riichi opponents; does not ensure safety against other opponents.','Deal-in counts are payment events, not deal-in rounds.','Replay uses original observations and never passes hidden log information to value network.'])
outfile=d/'value_defense_analysis.json';outfile.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in out.items() if k not in ('cases','value')},ensure_ascii=False),flush=True)
print(json.dumps({k:v for k,v in out['value'].items() if k!='by_game'},ensure_ascii=False),flush=True)
print('OUTPUT',outfile,flush=True)
