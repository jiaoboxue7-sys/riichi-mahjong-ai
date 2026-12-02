"""Bounded public-sidecar reader; original shards and labels are unchanged."""
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from build_v6_public_context import EXPANDED_SHA, ORIGINAL_SHA, SOURCE_FILES, ROOT, load_corpus, sha
from tenhou_pipeline import array_batches
from train_tenhou_imitation import permute_suits
from v6_common import corpus, epoch_rng
from v6_public_context import SCHEMA, global_extra, require


def expanded_corpus(root):
    digest,records=load_corpus(root)
    sets,_=corpus(root,expected_sha=digest)
    # Keep the old diagnostic weight definition. The new recipe itself remains
    # unweighted; changing corpus counts must not redefine weighted validation NLL.
    _,weights=corpus(Path(__file__).resolve().parent/'tenhou_data_v2')
    return sets,weights,digest


class PublicBatchProvider:
    def __init__(self, data, context, *, max_bytes=32*1024**2, expected_manifest=None):
        self.data,self.context=Path(data).resolve(),Path(context).resolve()
        self.manifest_path=self.context/'manifest.json'
        blob=self.manifest_path.read_bytes()
        self.manifest_sha=hashlib.sha256(blob).hexdigest()
        if expected_manifest is not None and self.manifest_sha != expected_manifest:
            raise ValueError('Public manifest changed')
        m=json.loads(blob)
        require(m.get('schema')==SCHEMA and m.get('completed') is True,'Public sidecars incomplete/incompatible')
        require(m.get('dataset_manifest_sha256')==sha(self.data/'dataset_manifest.json'), 'Public/data manifest mismatch')
        require(m.get('source_files_sha256')=={f:sha(ROOT/f) for f in SOURCE_FILES},
                'Public feature/replay sources differ from the verified cache')
        verification=json.loads((self.context/'verification.json').read_text('utf-8'))
        require(verification.get('passed') is True and verification.get('completed') is True
                and verification.get('context_manifest_sha256')==self.manifest_sha
                and verification.get('dataset_manifest_sha256')==m['dataset_manifest_sha256'],
                'Missing/stale public source verification')
        self.records={r['id']:r for r in m['games']}
        require(len(self.records)==len(m['games']), 'Duplicate public game IDs')
        require(verification.get('games')==len(self.records)
                and verification.get('decisions')==sum(r['samples'] for r in m['games']),
                'Public verification coverage mismatch')
        require(max_bytes>=0,'Negative sidecar cache budget')
        self.max_bytes=max_bytes
        self.cache=OrderedDict()
        self.bytes=0

    def get(self, record):
        key=record['id']
        require(Path(key).name==key and '/' not in key and '\\' not in key, 'Unsafe sidecar ID')
        info=self.records.get(key)
        require(info is not None and info['samples']==record['samples']
                and info['split']==record['split']
                and info['source_shard_sha256']==record['shard_sha256'], 'Missing/mismatched public record')
        path=self.context/'sidecars'/(key+'.npz')
        stat=path.stat()
        identity=(key,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        if identity in self.cache:
            self.cache.move_to_end(identity);return self.cache[identity]
        blob=path.read_bytes()
        require(hashlib.sha256(blob).hexdigest()==info['sha256'],'Public sidecar checksum mismatch')
        with np.load(io.BytesIO(blob),allow_pickle=False) as z:
            d={k:z[k] for k in z.files}
        n=record['samples']
        require(str(d['schema'])==SCHEMA and str(d['source_shard_sha'])==record['shard_sha256'],'Public sidecar schema/source mismatch')
        require(d['visible'].shape==(n,34) and d['visible'].dtype==np.uint8
                and (d['visible']<=4).all(),'Invalid visible counts')
        require(d['public_raw'].shape==(n,11) and d['public_raw'].dtype==np.uint8
                and d['labels'].shape==d['kinds'].shape==(n,), 'Invalid sidecar dimensions/type')
        d['global_extra']=global_extra(d['public_raw'])
        for a in d.values():a.flags.writeable=False
        size=sum(a.nbytes for a in d.values())
        if size<=self.max_bytes:
            while self.cache and self.bytes+size>self.max_bytes:
                _,old=self.cache.popitem(last=False);self.bytes-=sum(a.nbytes for a in old.values())
            self.cache[identity]=d;self.bytes+=size
        return d

    def batches(self,root,records,*,cache,rng=None):
        require(Path(root).resolve()==self.data,'Reader data root mismatch')
        records=list(records)
        mapping={r['id']:r for r in records}
        for inputs,labels,kinds,identities in array_batches(root,records,rng=rng,cache=cache,identities=True):
            visible=np.empty((len(labels),34,1),dtype=np.float32)
            extra=np.empty((len(labels),14),dtype=np.float32)
            for key in dict.fromkeys(g for g,_ in identities):
                positions=np.array([i for i,(g,_) in enumerate(identities) if g==key])
                rows=np.array([identities[i][1] for i in positions])
                d=self.get(mapping[key])
                require(np.array_equal(labels.numpy()[positions],d['labels'][rows])
                        and np.array_equal(kinds.numpy()[positions],d['kinds'][rows]), 'Public row/label alignment mismatch')
                visible[positions,:,0]=d['visible'][rows]/4
                extra[positions]=d['global_extra'][rows]
            tiles,state,actions,mask=inputs
            yield (torch.cat((tiles,torch.from_numpy(visible)),-1),
                   torch.cat((state,torch.from_numpy(extra)),-1),actions,mask),labels,kinds

    def training_batches(self,root,records,seed,epoch,cache):
        rng,suits=epoch_rng(seed,epoch,0),epoch_rng(seed,epoch,1)
        for inputs,labels,kinds in self.batches(root,records,cache=cache,rng=rng):
            yield permute_suits(inputs,suits.permutation(3).tolist()),labels,kinds

    def validation_batches(self,root,records,cache):
        yield from self.batches(root,records,cache=cache)
