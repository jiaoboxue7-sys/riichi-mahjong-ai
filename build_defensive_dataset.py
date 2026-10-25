"""Enrich the EXACT existing match/split corpus, without changing human labels."""
import json
from pathlib import Path
import time
from collections import defaultdict, deque
import hashlib
import numpy as np

from build_tenhou_dataset import checksum, save_shard
from defensive_policy import encode_defensive, NAMES, EXTRA
from tenhou_replay import replay_game


def main():
    source=Path('tenhou_data')
    root=source/'defensive_v1'
    (root/'shards').mkdir(parents=True,exist_ok=True)
    old=json.loads((source/'dataset_manifest.json').read_text(encoding='utf-8'))
    report={k:v for k,v in old.items() if k not in ('games','rejected','code_sha256')}
    report.update(schema='tenhou-defensive-afterstate-v1',games=[],rejected=[],
                  parent_manifest_sha256=checksum(source/'dataset_manifest.json'),
                  action_size=85+EXTRA,feature_names=NAMES,
                  code_sha256={n:checksum(n) for n in ('defensive_policy.py','tenhou_replay.py','env_adapter.py')})
    start=time.time()
    for i,record in enumerate(old['games']):
        raw=source/'raw'/(record['id']+'.xml')
        if checksum(raw)!=record['raw_sha256']:
            raise ValueError('Source hash mismatch')
        x,y,k,audit=replay_game(raw,sample_encoder=encode_defensive)
        if len(x)!=record['samples'] or audit!=record['round_audit']:
            raise ValueError('Reconstruction differs from previously validated corpus')
        # The engine returns simultaneous responders in hash-map order, which
        # can differ between processes. Align by COMPLETE observable inputs,
        # then verify labels independently; never use labels to pick a match.
        def fingerprint(tiles,glob,actions):
            return hashlib.sha256(b''.join(np.asarray(v,dtype=np.float16).tobytes()
                for v in (tiles,glob,actions))).hexdigest()
        lookup=defaultdict(deque)
        for j,item in enumerate(x):
            lookup[fingerprint(item.tiles,item.global_state,item.actions[:,:85])].append(j)
        with np.load(source/'shards'/(record['id']+'.npz')) as original:
            order=[]
            for j in range(len(original['labels'])):
                lo,hi=original['offsets'][j:j+2]
                key=fingerprint(original['tiles'][j],original['global_state'][j],original['actions'][lo:hi])
                if not lookup[key]:
                    raise ValueError('New replay has a different observable sample')
                order.append(lookup[key].popleft())
        x,y,k=([x[j] for j in order],[y[j] for j in order],[k[j] for j in order])
        path=root/'shards'/(record['id']+'.npz')
        save_shard(path,x,y,k)
        # Prove action ordering and human labels are unchanged for every sample.
        with np.load(source/'shards'/(record['id']+'.npz')) as before, np.load(path) as after:
            for field in ('labels','kinds','offsets','tiles','global_state'):
                if not np.array_equal(before[field],after[field]):
                    raise ValueError('Changed original training labels or observations')
            if not np.array_equal(before['actions'],after['actions'][:,:85]):
                raise ValueError('Changed action ordering')
        report['games'].append({**record,'shard_sha256':checksum(path)})
        if (i+1)%4==0 or i==len(old['games'])-1:
            print(f'Enriched {i+1}/{len(old["games"])} games; elapsed={time.time()-start:.1f}s',flush=True)
            (root/'dataset_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    report['elapsed_seconds']=time.time()-start
    (root/'dataset_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
