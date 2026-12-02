"""Replay frozen V6 benchmark states and compare three checkpoints without training."""
from collections import Counter
import json
from pathlib import Path
import torch

from env_adapter import MatchAdapter
from play_match import match_result
from riichienv.convert import tid_to_mjai
from v6_policy import forward_policy
from v6_public_context import encode_public
from v6_public_policy import collate_public, load_public_checkpoint

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / 'diagnostics/v6_vs_3mortal_16seeds'
PATHS = [ROOT/'v6_20261030/frozen_public_5000_20261102/reference_epoch17.pth',
         ROOT/'rl_runs/v6_ppo_trial_01/update_0001.pth', ROOT/'rl_runs/v6_ppo_trial_01/update_0002.pth']
NAMES = ['baseline', 'update1', 'update2']


def main():
    torch.set_num_threads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    models = [load_public_checkpoint(path)[0].to(device).eval() for path in PATHS]
    report = json.loads((BENCH/'report.json').read_text(encoding='utf8'))
    totals = Counter(); kinds = {name: Counter() for name in NAMES}; changes = {name: Counter() for name in ('baseline_to_update1','update1_to_update2','baseline_to_update2')}
    examples = []; batch = []

    def flush():
        if not batch: return
        encoded = [x['encoded'] for x in batch]
        tensors = tuple(t.to(device) for t in collate_public(encoded))
        with torch.inference_mode():
            selected = [forward_policy(model, tensors)[1].argmax(-1).cpu().tolist() for model in models]
        for j, entry in enumerate(batch):
            actions = [entry['candidates'][encoded[j].indices[indices[j]]] for indices in selected]
            totals['states'] += 1
            totals['baseline_replay_match'] += actions[0].key() == entry['recorded_key']
            for n, action in zip(NAMES, actions): kinds[n][action.kind] += 1
            for label, first, second in [('baseline_to_update1',0,1),('update1_to_update2',1,2),('baseline_to_update2',0,2)]:
                a,b=actions[first],actions[second]
                changed = a.key() != b.key()
                changes[label]['changed'] += changed
                changes[label]['type_changed'] += a.kind != b.kind
                if changed:
                    changes[label][a.kind+'->'+b.kind] += 1
                    if len(examples)<20 and label=='baseline_to_update2':
                        def describe(c): return {'kind':c.kind,'tile':None if c.tile is None else tid_to_mjai(c.tile), 'consume':[tid_to_mjai(t) for t in c.consume_tiles]}
                        examples.append({'seed':entry['seed'],'seat':entry['seat'],'step':entry['step'],
                                         'riichi_threat':entry['threat'], 'baseline':describe(a),'update1':describe(actions[1]),'update2':describe(b)})
        batch.clear()

    for number,row in enumerate(report['games'],1):
        seed,seat=row['seed'],row['seat']
        record=json.loads((BENCH/f'v6_{seed}_{seat}.json').read_text(encoding='utf8'))
        game=MatchAdapter(seed)
        for step, saved in enumerate(record['actions']):
            views=game.views()
            choices={p:next(i for i,c in enumerate(v.candidates) if c.key()==saved[str(p)]) for p,v in views.items()}
            if seat in views:
                v=views[seat]; x=encode_public(v)
                if len(x.indices)>1:
                    batch.append({'encoded':x,'candidates':v.candidates,'recorded_key':saved[str(seat)],
                                  'seed':seed,'seat':seat,'step':step,'threat':any(v.riichi_declared[p] for p in range(4) if p!=seat)})
                    if len(batch)>=256: flush()
            game.step(choices)
        if match_result(game)!=record['result']: raise RuntimeError('Replay mismatch')
        if number%8==0: print(f'replayed {number}/{len(report["games"])}',flush=True)
    flush()
    output={'states_source':'baseline V6 trajectories; nontrivial encoded decisions only', 'device':device,
            'models':[str(p) for p in PATHS], 'totals':dict(totals),'action_kinds':{k:dict(v) for k,v in kinds.items()},
            'changes':{k:dict(v) for k,v in changes.items()},'examples':examples}
    (BENCH/'rl_behavior_comparison.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in output.items() if k!='examples'},indent=2),flush=True)


if __name__=='__main__': main()
