"""Public-input unit tests: artificial data, no generated matches/formal runs."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from env_adapter import Candidate
from full_policy import encode
from train_tenhou_imitation import permute_suits
from tests.test_v6_policy import fixture, temporary_directory
from tests.test_v6_evaluation import own_corpus
from v6_public_context import public_values, global_extra, encode_public, SCHEMA
from v6_public_policy import PublicContextPolicy, collate_public
from v6_public_pipeline import PublicBatchProvider
from v6_policy import V6Policy, FORMAT, PUBLIC_FORMAT, forward_policy, load_checkpoint, save_checkpoint
from v6_losses import optimizer_update
from v6_common import corpus, run_config, epoch_updates
from tenhou_pipeline import ShardCache, array_batches
from build_v6_public_context import sha, SOURCE_FILES, ROOT
from train_v6 import fit


def view(**changes):
    hand=tuple(range(0,52,4))+(53,)
    d=dict(player_id=0,hand=hand,counts=tuple(np.bincount(np.array(hand)//4,minlength=34)),
        candidates=(Candidate('discard',0,()),Candidate('discard',53,())),drawn_tile=53,
        scores=(25000,)*4,discards=((),)*4,melds=((),)*4,dora_indicators=(108,),
        riichi_declared=(False,)*4,oya=0,round_wind=0,honba=0,riichi_sticks=0,
        meld_opened=((),)*4,public_events=(),kyoku_number=1)
    d.update(changes)
    if 'hand' in changes:d['counts']=tuple(np.bincount(np.array(d['hand'])//4,minlength=34))
    return SimpleNamespace(**d)


def extended_fixture():
    inputs,y,k=fixture()
    raw=np.zeros((len(y),11),dtype=np.uint8);raw[:,0]=1;raw[:,1]=69;raw[:,2]=1
    extra=torch.from_numpy(global_extra(raw))
    return (torch.cat((inputs[0],torch.full((len(y),34,1),.25)),-1),
            torch.cat((inputs[1],extra),-1),*inputs[2:]),y,k


def sidecars(root,manifest):
    out=root/'public';out.mkdir();(out/'sidecars').mkdir()
    records=[]
    for r in manifest['games']:
        with np.load(root/'shards'/(r['id']+'.npz'),allow_pickle=False) as z:
            n=r['samples'];raw=np.zeros((n,11),dtype=np.uint8)
            raw[:,0]=np.arange(n)%4+1;raw[:,1]=69;raw[:,2]=1
            visible=np.tile((np.arange(34)%5).astype(np.uint8),(n,1))
            target=out/'sidecars'/(r['id']+'.npz')
            np.savez_compressed(target,visible=visible,public_raw=raw,row_sha=np.zeros(n,dtype='S32'),
                labels=z['labels'],kinds=z['kinds'],source_shard_sha=np.array(r['shard_sha256']),schema=np.array(SCHEMA))
        records.append(dict(id=r['id'],split=r['split'],samples=n,sha256=sha(target),source_shard_sha256=r['shard_sha256']))
    m=dict(schema=SCHEMA,completed=True,dataset_manifest_sha256=sha(root/'dataset_manifest.json'),games=records,
           source_files_sha256={f:sha(ROOT/f) for f in SOURCE_FILES})
    (out/'manifest.json').write_text(json.dumps(m),'utf-8')
    (out/'verification.json').write_text(json.dumps(dict(passed=True,completed=True,
        context_manifest_sha256=sha(out/'manifest.json'),dataset_manifest_sha256=m['dataset_manifest_sha256'],
        games=len(records),decisions=sum(r['samples'] for r in records))),'utf-8')
    return out


class PublicFeaturesTests(unittest.TestCase):
    def test_initial_draw_kyoku_and_independent_of_event_fragment(self):
        v=view(kyoku_number=4)
        visible,raw=public_values(v)
        self.assertEqual(raw[:3].tolist(),[4,69,1])
        self.assertEqual(int(visible.sum()),15)
        v.public_events=(('tsumo',3,'9s',False,-1,()),)*40
        np.testing.assert_array_equal(public_values(v)[1],raw)
        extra=global_extra(raw[None])[0]
        np.testing.assert_array_equal(extra[:4],[0,0,0,1])
        self.assertAlmostEqual(float(extra[4]),69/70,places=6)

    def test_open_call_and_river_meld_physical_deduplication(self):
        v=view(hand=tuple(range(0,40,4))+(53,),melds=(((60,64,68),),(),(),()),
               meld_opened=((True,),(),(),()),discards=((),(60,),(),()))
        visible,raw=public_values(v)
        self.assertEqual(visible[15],1)
        self.assertEqual(raw[1],69)
        self.assertEqual(raw[2],0)
        self.assertEqual(raw[3:7].tolist(),[1,0,0,0])

    def test_ankan_menzen_and_rinshan_conservation(self):
        v=view(hand=tuple(range(0,40,4))+(53,),melds=(((80,81,82,83),),(),(),()),
               meld_opened=((False,),(),(),()))
        visible,raw=public_values(v)
        self.assertEqual(visible[20],4)
        self.assertEqual(raw[1],68)
        self.assertEqual(raw[2],1)
        self.assertEqual(raw[7],1)
        response=view(hand=tuple(range(0,52,4)),drawn_tile=None,
            discards=((80,),(),(),()),candidates=(Candidate('pass',None,()),))
        self.assertEqual(public_values(response)[1][1],69)
        exhausted=view(hand=tuple(range(0,52,4)),drawn_tile=None,dora_indicators=(128,),
            discards=(tuple(range(52,122)),(),(),()),candidates=(Candidate('pass',None,()),))
        self.assertEqual(public_values(exhausted)[1][1],0)

    def test_privacy_labels_and_legacy_features_preserved(self):
        v=view();a=encode_public(v);old=encode(v)
        v.wall=(90,91);v.opponent_hands=((1,2),);v.true_choice=1;v.future_result=99999
        b=encode_public(v)
        for name in ['tiles','global_state','actions']:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        np.testing.assert_array_equal(a.tiles[:,:20],old.tiles)
        np.testing.assert_array_equal(a.global_state[:32],old.global_state)
        self.assertEqual(a.indices,old.indices)

    def test_invalid_missing_and_boundary_inputs(self):
        for v in [view(kyoku_number=0),view(kyoku_number=True),view(meld_opened=()),
                  view(hand=(0,0)),view(melds=(((80,81,82),),(),(),()),meld_opened=((False,),(),(),())),
                  view(dora_indicators=(999,))]:
            with self.subTest(v=v),self.assertRaises(ValueError):public_values(v)
        with self.assertRaises(ValueError):global_extra(np.zeros((1,14),dtype=np.uint8))
        self.assertEqual(global_extra(np.empty((0,11),dtype=np.uint8)).shape,(0,14))
        with self.assertRaises(ValueError):collate_public([])

    def test_online_collation_and_suit_augmentation(self):
        v=view();x=encode_public(v)
        actual=permute_suits(collate_public([x]),[2,0,1])
        mapping={s*9+n:j*9+n for j,s in enumerate([2,0,1]) for n in range(9)}
        mapping.update({i:i for i in range(27,34)})
        def tile(t):return mapping[t//4]*4+t%4
        w=deepcopy(v);w.hand=tuple(tile(t) for t in v.hand);w.counts=tuple(np.bincount(np.array(w.hand)//4,minlength=34))
        w.drawn_tile=tile(v.drawn_tile);w.dora_indicators=tuple(tile(t) for t in v.dora_indicators)
        w.candidates=tuple(Candidate(c.kind,tile(c.tile),()) for c in v.candidates)
        expected=collate_public([encode_public(w)])
        for a,b in zip(actual,expected):self.assertTrue(torch.equal(a,b))


class PublicModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_shape_parameter_budget_and_initial_common_weights(self):
        torch.manual_seed(77);old=V6Policy(16,1,4,block_dropout=.1,riichi_head_dropout=.1).eval()
        torch.manual_seed(77);new=PublicContextPolicy(16,1,4).eval()
        self.assertEqual(sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters()),15*16)
        for key,value in old.state_dict().items():
            actual=new.state_dict()[key]
            if key=='tile_features.weight':actual=actual[:,:20]
            if key=='global_features.weight':actual=actual[:,:32]
            self.assertTrue(torch.equal(value,actual),key)
        inputs,_,_=extended_fixture();base=(inputs[0][:,:,:20],inputs[1][:,:32],*inputs[2:])
        with torch.inference_mode():
            for a,b in zip(forward_policy(old,base),forward_policy(new,inputs)):
                self.assertTrue(torch.allclose(a,b,atol=1e-6,rtol=1e-6))

    def test_public_schema_roundtrip_and_old_schema_rejected(self):
        x,y,k=extended_fixture();m=PublicContextPolicy(16,1,4).eval()
        with temporary_directory() as td:
            path=Path(td)/'new.pth';save_checkpoint(m,path)
            loaded,meta=load_checkpoint(path,expected_format=PUBLIC_FORMAT)
            self.assertEqual(meta['public_context']['schema'],SCHEMA)
            with torch.inference_mode():
                for a,b in zip(forward_policy(m,x),forward_policy(loaded,x)):self.assertTrue(torch.equal(a,b))
            with self.assertRaises(ValueError):load_checkpoint(path,expected_format=FORMAT)
            data=torch.load(path,weights_only=True);data['public_context']['global_size']=45;torch.save(data,path)
            with self.assertRaises(ValueError):load_checkpoint(path,expected_format=PUBLIC_FORMAT)

    def test_synthetic_backward_new_columns_finite_and_masked(self):
        x,y,k=extended_fixture();m=PublicContextPolicy(16,1,4).train()
        optimizer=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
        stats=optimizer_update(m,optimizer,x,y,recipe='new',weights=torch.ones(12,dtype=torch.float64),micro_size=4)
        self.assertEqual(stats['counts']['all'],len(y))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        self.assertGreater(float(m.tile_features.weight.grad[:,20].abs().sum()),0)
        with torch.inference_mode():
            final=forward_policy(m.eval(),x)[1]
            self.assertTrue(torch.isneginf(final[~x[3]]).all())
        bad=list(x);bad[1]=bad[1].clone();bad[1][0,32:36]=0
        with self.assertRaises(ValueError):forward_policy(m,tuple(bad))
        with self.assertRaises(ValueError):forward_policy(m,(x[0][:,:,:20],x[1][:,:32],*x[2:]))


class PublicReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_reader_identity_augmentation_and_epoch_budget(self):
        with temporary_directory() as td:
            root=Path(td);_,_,_,manifest=own_corpus(root);out=sidecars(root,manifest)
            sets,weights=corpus(root,expected_sha=sha(root/'dataset_manifest.json'))
            reader=PublicBatchProvider(root,out,max_bytes=0)
            raw=list(array_batches(root,sets['validation'],cache=ShardCache(0)))
            public=list(reader.validation_batches(root,sets['validation'],ShardCache(0)))
            self.assertEqual(len(raw),len(public))
            for (a,y,k),(b,z,l) in zip(raw,public):
                self.assertTrue(torch.equal(a[0],b[0][:,:,:20]));self.assertTrue(torch.equal(a[1],b[1][:,:32]))
                for u,v in zip(a[2:]+(y,k),b[2:]+(z,l)):self.assertTrue(torch.equal(u,v))
            first=list(reader.training_batches(root,sets['train'],20261030,1,ShardCache(0)))
            second=list(reader.training_batches(root,sets['train'],20261030,1,ShardCache(0)))
            self.assertEqual(len(first),epoch_updates(sets['train'],20261030,1))
            for a,b in zip(first[0][0],second[0][0]):self.assertTrue(torch.equal(a,b))

    def test_reader_rejects_bad_checksum_missing_record_and_incomplete_manifest(self):
        with temporary_directory() as td:
            root=Path(td);_,_,_,manifest=own_corpus(root);out=sidecars(root,manifest)
            reader=PublicBatchProvider(root,out)
            r=manifest['games'][0];path=out/'sidecars'/(r['id']+'.npz')
            path.write_bytes(path.read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError,'checksum'):reader.get(r)
            reader.records.clear()
            with self.assertRaises(ValueError):reader.get(r)
            m=json.loads((out/'manifest.json').read_text('utf-8'));m['completed']=False
            (out/'manifest.json').write_text(json.dumps(m),'utf-8')
            with self.assertRaises(ValueError):PublicBatchProvider(root,out)

    def test_reader_requires_current_source_verification(self):
        with temporary_directory() as td:
            root=Path(td);_,_,_,manifest=own_corpus(root);out=sidecars(root,manifest)
            v=json.loads((out/'verification.json').read_text('utf-8'));v['context_manifest_sha256']='bad'
            (out/'verification.json').write_text(json.dumps(v),'utf-8')
            with self.assertRaisesRegex(ValueError,'verification'):PublicBatchProvider(root,out)

    def test_reader_rejects_signed_raw_context_and_wrong_row_labels(self):
        for corrupt in ['signed','labels']:
            with self.subTest(corrupt=corrupt),temporary_directory() as td:
                root=Path(td);_,_,_,manifest=own_corpus(root);out=sidecars(root,manifest)
                r=manifest['games'][0];path=out/'sidecars'/(r['id']+'.npz')
                with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
                if corrupt=='signed':d['public_raw']=d['public_raw'].astype(np.int16);d['public_raw'][0,1]=-1
                else:d['labels']=d['labels'].copy();d['labels'][0]+=1
                np.savez_compressed(path,**d)
                m=json.loads((out/'manifest.json').read_text('utf-8'));m['games'][0]['sha256']=sha(path)
                (out/'manifest.json').write_text(json.dumps(m),'utf-8')
                v=json.loads((out/'verification.json').read_text('utf-8'));v['context_manifest_sha256']=sha(out/'manifest.json')
                (out/'verification.json').write_text(json.dumps(v),'utf-8')
                reader=PublicBatchProvider(root,out)
                with self.assertRaises(ValueError):list(reader.validation_batches(root,[r],ShardCache(0)))

    def test_plan_only_never_constructs_model_or_starts_fit(self):
        from train_v6_public import main
        from build_v6_public_context import EXPANDED_SHA
        with temporary_directory() as td:
            root=Path(td);own_corpus(root)
            sets,weights=corpus(root,expected_sha=sha(root/'dataset_manifest.json'))
            destination=root/'never_created'
            with patch('train_v6_public.expanded_corpus',return_value=(sets,weights,EXPANDED_SHA)), \
                 patch('train_v6_public.V6Policy') as model,patch('train_v6_public.fit') as train, \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                main(['--data',str(root),'--features','baseline','--plan-only','--output',str(destination)])
            model.assert_not_called();train.assert_not_called()
            self.assertFalse(destination.exists())
            self.assertFalse(json.loads(output.getvalue())['training_started'])

    def test_real_synthetic_fit_saves_new_schema_and_diagnostics(self):
        # One tiny owned-fixture optimizer update; no real data or formal run.
        with temporary_directory() as td:
            root=Path(td);_,_,_,manifest=own_corpus(root);out=sidecars(root,manifest)
            reader=PublicBatchProvider(root,out)
            sets,weights=corpus(root,expected_sha=sha(root/'dataset_manifest.json'))
            config=run_config('D',20261030,'dropout010');config.update(width=16,layers=1,heads=4,public_context_schema=SCHEMA)
            dest=root/'run';dest.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                report=fit(PublicContextPolicy(16,1,4),root=root,sets=sets,weights=weights,config=config,
                    output=dest,device='cpu',cache=ShardCache(0),epochs=1,batch_provider=reader)
            self.assertEqual(report['updates'],1)
            self.assertTrue((dest/'best_diagnostic_primary.pth').exists())
            m,meta=load_checkpoint(dest/'last.pth',expected_format=PUBLIC_FORMAT)
            self.assertEqual(meta['format'],PUBLIC_FORMAT)
            self.assertFalse(meta['training_complete'])


if __name__=='__main__':unittest.main()
