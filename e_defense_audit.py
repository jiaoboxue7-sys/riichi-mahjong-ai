"""Frozen E1 audit. Branch only one discard, never feed hidden state to the policy."""
import json
from datetime import datetime
import torch
from train_e import E1, TRACES, provenance, check_heads, pool, sha, load
from e_outcomes import split
from e_policy import heads, features
from env_adapter import ROOT, MatchAdapter, Candidate
from v6_public_context import encode_public
from v6_public_policy import load_public_checkpoint, collate_public


def audit(i, base, model):
    rec = load(TRACES[i])
    seat = rec['learner_seat']
    game = MatchAdapter(rec['seed'])
    rounds = []
    for e in rec['mjai_events']:
        if e['type'] == 'start_kyoku':
            rounds.append(False)
        if e['type'] == 'hora' and e['target'] == seat and e['actor'] != seat:
            rounds[-1] = True
    states, rows = [], []
    cursor, hand = 0, -1
    for saved in rec['actions']:
        log = game.env.mjai_log
        hand += sum(e['type']=='start_kyoku' for e in log[cursor:])
        cursor = len(log)
        views = game.views()
        choices = {p:next(k for k,c in enumerate(v.candidates) if c.key()==saved[str(p)]) for p,v in views.items()}
        if seat in views:
            v = views[seat]
            s = encode_public(v)
            if len(s.indices)>1:
                chosen = next(j for j,k in enumerate(s.indices) if v.candidates[k].key()==saved[str(seat)])
                risk = {}
                threats = [p for p in range(4) if p!=seat and v.riichi_declared[p]]
                for j,k in enumerate(s.indices):
                    c = v.candidates[k]
                    if c.kind != 'discard':
                        continue
                    branch = game.env.clone()
                    response = branch.step({seat:game.observations[seat].legal_actions()[k]})
                    danger = any(Candidate.from_action(a).kind=='ron' for p,o in response.items() if p!=seat for a in o.legal_actions())
                    gen = bool(threats) and all(c.tile//4 in {t//4 for t in v.discards[p]} for p in threats)
                    risk[j] = [int(danger),int(gen)]
                states.append(s)
                rows.append(dict(hand=hand,deal=int(rounds[hand]),chosen=chosen,threat=bool(threats),risk=risk))
        game.step(choices)
    if game.env.mjai_log != rec['mjai_events']:
        raise ValueError('Replay mismatch')
    x,y = torch.load(E1/'features'/f'{i:04d}.pt',map_location='cpu',weights_only=True)
    if [r['deal'] for r in rows] != (1-y[:,1]).tolist():
        raise ValueError('Cache labels disagree')
    for start in range(0,len(states),32):
        b = collate_public(states[start:start+32])
        logits, f = features(base,b)
        pred = 1-model(f).sigmoid()[...,1]
        for k,r in enumerate(rows[start:start+32]):
            r['p'] = float(pred[k,r['chosen']])
            for j,z in r['risk'].items():
                z.extend([float(pred[k,j]),float(logits[k,j])])
    return dict(game=i,rounds=len(rounds),deals=sum(rounds),rows=rows)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    ck = check_heads(provenance())
    base,_ = load_public_checkpoint(pool.BASE)
    model = heads(base.width).eval()
    model.load_state_dict(ck['heads'])
    out = ROOT/'diagnostics'/('e_defense_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    print(out,flush=True)
    for n,i in enumerate(split()[1],1):
        result = audit(i,base.eval(),model)
        (out/f'{i:04d}.json').write_text(json.dumps(result,allow_nan=False))
        if n%16==0:
            print(n,flush=True)
    print(sha(E1/'best.pt'))


if __name__ == '__main__':
    main()
