"""Strict replay, public histories and isolated oracle labels; reuse old features."""
from collections import defaultdict,deque
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np

from build_tenhou_dataset import checksum
from event_policy import sequence
from event_labels import oracle
from tenhou_replay import replay_game


def fingerprint(tiles,glob,actions):
    return hashlib.sha256(b''.join(np.asarray(x,dtype=np.float16).tobytes() for x in (tiles,glob,actions))).digest()


def main():
    oldroot=Path('tenhou_data/defensive_v1'); root=Path('tenhou_data/events_v1')
    (root/'shards').mkdir(parents=True,exist_ok=True)
    old=json.loads((oldroot/'dataset_manifest.json').read_text())
    report=dict(schema='public-event-multitask-v1',games=[],summary=old['summary'],
        parent_manifest_sha256=checksum(oldroot/'dataset_manifest.json'),
        code_sha256={n:checksum(n) for n in ('event_policy.py','event_labels.py','env_adapter.py','tenhou_replay.py')},
        risk_target='engine legal ron on a candidate discard, independently per opponent',
        loss_target='ordinary visible-dora conditional ron payment + honba; excludes ura and situational bonuses',
        rank_target='actual final match rank, initial-seat tie break',hidden_inputs=False)
    started=time.time()
    for i,r in enumerate(old['games']):
        path=Path('tenhou_data/raw')/(r['id']+'.xml')
        if checksum(path)!=r['raw_sha256']: raise ValueError('Raw SHA mismatch')
        final=next(e for e in reversed(list(ET.fromstring(path.read_bytes()))) if 'owari' in e.attrib)
        scores=[round(float(v)*100) for v in final.attrib['owari'].split(',')[::2]]
        order=sorted(range(4),key=lambda p:(-scores[p],p))
        captured=[]
        def observe(env,view,x,label,kind):
            tokens,context=sequence(view)
            targets=oracle(env,view,x)
            captured.append((fingerprint(x.tiles,x.global_state,x.actions),tokens,context,*targets,order.index(view.player_id),label))
        samples,labels,kinds,audit=replay_game(path,sample_observer=observe)
        if len(samples)!=r['samples'] or audit!=r['round_audit']: raise ValueError('Replay differs from verified corpus')
        del samples
        lookup=defaultdict(deque)
        for row in captured: lookup[row[0]].append(row)
        with np.load(oldroot/'shards'/(r['id']+'.npz')) as src:
            rows=[]
            for j,label in enumerate(src['labels']):
                lo,hi=src['offsets'][j:j+2]
                key=fingerprint(src['tiles'][j],src['global_state'][j],src['actions'][lo:hi,:85])
                row=lookup[key].popleft()
                if row[-1]!=label: raise ValueError('Human label changed')
                rows.append(row)
            payload={n:src[n].copy() for n in src.files}
        payload.update(tokens=np.stack([r[1] for r in rows]).astype(np.uint8),
            public_context=np.stack([r[2] for r in rows]).astype(np.float16),
            risk=np.concatenate([r[3] for r in rows]).astype(np.uint8),
            payments=np.concatenate([r[4] for r in rows]).astype(np.float16),
            risk_mask=np.concatenate([r[5] for r in rows]),loss_mask=np.concatenate([r[6] for r in rows]),
            rank=np.array([r[7] for r in rows],dtype=np.uint8))
        out=root/'shards'/(r['id']+'.npz');np.savez_compressed(out,**payload)
        report['games'].append({**r, 'shard_sha256':checksum(out),
            'risk_positive':int(payload['risk'].sum()),'risk_exposures':int(payload['risk_mask'].sum()),
            'loss_labels':int(payload['loss_mask'].sum())})
        report['elapsed_seconds']=time.time()-started
        (root/'dataset_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        if (i+1)%8==0 or i==len(old['games'])-1:
            print(f'Validated and labeled {i+1}/192 matches; elapsed={time.time()-started:.1f}s',flush=True)


if __name__=='__main__': main()
