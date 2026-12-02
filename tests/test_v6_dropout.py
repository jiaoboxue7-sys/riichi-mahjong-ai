"""Dropout and diagnostic checkpoints: owned fixtures, no engine instances."""
import contextlib
import copy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch
from torch import nn

from evaluate_v6 import score_batches, posthoc
from tenhou_pipeline import ShardCache
from train_v6 import CheckpointSelection, fit, main
from v4_statistics import sha256
from v6_common import run_config, training_output, corpus, MANIFEST_SHA, OUTPUT_ROOT
from v6_losses import optimizer_update
from v6_policy import (V6Policy, FORMAT, REGULARIZATION_SCHEMA, make_model, forward_policy,
                       save_checkpoint, load_checkpoint, parameter_counts)
from tests.test_v6_policy import fixture, temporary_directory
from tests.test_v6_evaluation import own_corpus


class DropoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_parameters_keys_initialization_and_evaluation_unchanged(self):
        inputs,_,_=fixture()
        torch.manual_seed(204)
        plain=V6Policy(16,2,4)
        torch.manual_seed(204)
        regularized=V6Policy(16,2,4,block_dropout=.1,riichi_head_dropout=.1)
        self.assertEqual(list(plain.state_dict()),list(regularized.state_dict()))
        for name,value in plain.state_dict().items():
            self.assertTrue(torch.equal(value,regularized.state_dict()[name]),name)
        plain.eval();regularized.eval()
        for a,b in zip(forward_policy(plain,inputs),forward_policy(regularized,inputs)):
            self.assertTrue(torch.equal(a,b))
        big=V6Policy(block_dropout=.1,riichi_head_dropout=.1)
        self.assertEqual(parameter_counts(big)['total'],4728066)
        modules=[m for m in big.block.modules() if isinstance(m,nn.Dropout)]
        self.assertEqual(len(modules),24)
        self.assertTrue(all(m.p==.1 for m in modules))
        self.assertEqual(big.riichi_dropout.p,.1)

    def test_train_randomness_rng_replay_and_eval_determinism(self):
        inputs,_,_=fixture()
        model=V6Policy(16,2,4,block_dropout=.1,riichi_head_dropout=.1).train()
        rng=torch.get_rng_state()
        first=forward_policy(model,inputs)
        second=forward_policy(model,inputs)
        self.assertFalse(torch.equal(first[1],second[1]))
        torch.set_rng_state(rng)
        replay=forward_policy(model,inputs)
        for a,b in zip(first,replay):self.assertTrue(torch.equal(a,b))
        model.eval()
        for a,b in zip(forward_policy(model,inputs),forward_policy(model,inputs)):
            self.assertTrue(torch.equal(a,b))
        # A separate parameter-free head dropout is also active with a plain trunk.
        head_only=V6Policy(16,1,4,riichi_head_dropout=.5).train()
        self.assertFalse(torch.equal(forward_policy(head_only,inputs)[2],forward_policy(head_only,inputs)[2]))

    def test_checkpoint_metadata_roundtrip_legacy_and_corruption(self):
        inputs,_,_=fixture()
        with temporary_directory() as td:
            path=Path(td)/'drop.pth'
            model=V6Policy(16,1,4,block_dropout=.1,riichi_head_dropout=.1).eval()
            save_checkpoint(model,path)
            saved=torch.load(path,weights_only=True)
            self.assertEqual(saved['regularization'],dict(schema=REGULARIZATION_SCHEMA,
                block_dropout=.1,riichi_head_dropout=.1))
            loaded,_=load_checkpoint(path,expected_format=FORMAT)
            self.assertEqual(loaded.block_dropout,.1)
            self.assertEqual(loaded.riichi_head_dropout,.1)
            for a,b in zip(forward_policy(model,inputs),forward_policy(loaded,inputs)):
                self.assertTrue(torch.equal(a,b))
            for reg in (None,{},dict(schema='bad',block_dropout=.1,riichi_head_dropout=.1),
                        dict(schema=REGULARIZATION_SCHEMA,block_dropout=1.,riichi_head_dropout=.1)):
                bad=copy.deepcopy(saved);bad['regularization']=reg;torch.save(bad,path)
                with self.assertRaises(ValueError):load_checkpoint(path,expected_format=FORMAT)
            missing=copy.deepcopy(saved);missing.pop('regularization')
            missing['config']={'profile':'dropout010'};torch.save(missing,path)
            with self.assertRaises(ValueError):load_checkpoint(path,expected_format=FORMAT)
            bad=copy.deepcopy(saved);bad['config']={'block_dropout':0.};torch.save(bad,path)
            with self.assertRaises(ValueError):load_checkpoint(path,expected_format=FORMAT)
            bad=copy.deepcopy(saved);bad['config']=[];torch.save(bad,path)
            with self.assertRaises(ValueError):load_checkpoint(path,expected_format=FORMAT)
            legacy=V6Policy(16,1,4).eval();save_checkpoint(legacy,path)
            old=torch.load(path,weights_only=True);old.pop('regularization');torch.save(old,path)
            restored,_=load_checkpoint(path,expected_format=FORMAT)
            self.assertEqual(restored.block_dropout,0.)
            for a,b in zip(forward_policy(legacy,inputs),forward_policy(restored,inputs)):
                self.assertTrue(torch.equal(a,b))

    def test_invalid_probabilities_and_legacy_recipe_rejection(self):
        for value in (-.1,1.,2.,float('nan'),float('inf'),True,'0.1',None):
            for key in ('block_dropout','riichi_head_dropout'):
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                    V6Policy(16,1,4,**{key:value})
        with self.assertRaises(ValueError):make_model('old',16,1,4,block_dropout=.1)

    def test_dropout_accumulation_counts_finite_update_and_reproducibility(self):
        inputs,y,_=fixture()
        batch=tuple(x.repeat((26,)+(1,)*(x.ndim-1))[:259] for x in inputs)
        y=y.repeat(26)[:259]
        a=V6Policy(16,1,4,block_dropout=.1,riichi_head_dropout=.1)
        b=copy.deepcopy(a)
        oa=torch.optim.AdamW(a.parameters(),lr=3e-4,weight_decay=.01)
        ob=torch.optim.AdamW(b.parameters(),lr=3e-4,weight_decay=.01)
        schedule=Mock()
        kw=dict(recipe='new',weights=torch.ones(12,dtype=torch.float64),micro_size=64)
        rng=torch.get_rng_state()
        with patch('torch.nn.utils.clip_grad_norm_',wraps=torch.nn.utils.clip_grad_norm_) as clip:
            one=optimizer_update(a,oa,batch,y,scheduler=schedule,**kw)
        torch.set_rng_state(rng)
        two=optimizer_update(b,ob,batch,y,**kw)
        self.assertEqual(clip.call_count,1)
        self.assertEqual(schedule.step.call_count,1)
        self.assertEqual(one['counts'],two['counts'])
        self.assertEqual(one['counts'],dict(all=259.,discard=103.,riichi=52.,call=78.))
        for p,q in zip(a.parameters(),b.parameters()):
            self.assertTrue(torch.isfinite(p).all())
            self.assertTrue(torch.equal(p,q))
        # No assertion against full-batch masks: different micro partitions use
        # different dropout RNG draws. p=0 equivalence stays in the old suite.

    def test_auxiliary_bce_uses_only_supervised_opportunities(self):
        inputs,y,k=fixture()
        model=V6Policy(16,1,4,block_dropout=.1,riichi_head_dropout=.1)
        scored=score_batches(model,[(inputs,y,k)],torch.ones(12),'cpu')
        p=scored['predictions']
        mask=p['opportunity']&np.isin(p['kind'],[0,5])
        r=p['r'][mask].astype(float);target=(p['kind'][mask]==5).astype(float)
        diagnostic=scored['report']['opportunity']['auxiliary_bce']
        self.assertEqual(diagnostic['denominator'],2)
        self.assertAlmostEqual(diagnostic['value'],float((np.logaddexp(0,r)-target*r).mean()),places=10)
        empty=score_batches(model,[(tuple(x[4:5] for x in inputs),y[4:5],k[4:5])],torch.ones(12),'cpu')
        self.assertEqual(empty['report']['opportunity']['auxiliary_bce'],dict(numerator=0.,denominator=0,value=None))


class ProfileAndSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_fixed_profile_and_output_isolation(self):
        config=run_config('D',20261030,'dropout010')
        self.assertEqual((config['width'],config['layers'],config['heads']),(256,8,8))
        self.assertEqual(config['weight_decay'],.01)
        self.assertEqual(config['block_dropout'],.1)
        self.assertEqual(config['riichi_head_dropout'],.1)
        self.assertEqual(config['dataset_manifest_sha256'],MANIFEST_SHA)
        self.assertFalse(config['early_stopping'])
        self.assertNotEqual(training_output('D',20261030),training_output('D',20261030,'dropout010'))
        self.assertEqual(run_config('D',20261030)['dropout'],0.)
        for arm in ('A','B','C'):
            with self.assertRaises(ValueError):run_config(arm,20261030,'dropout010')

    def test_plan_only_does_not_instantiate_model_or_train_or_create_output(self):
        argv=['--arm','D','--seed','20261030','--recipe','new','--width','256','--layers','8',
              '--heads','8','--profile','dropout010','--plan-only','--data',str(OUTPUT_ROOT.parent/'tenhou_data_v2')]
        before=training_output('D',20261030,'dropout010').exists()
        with patch('train_v6.make_model') as model,patch('train_v6.fit') as trainer, \
                patch('train_v6.new_output') as output,contextlib.redirect_stdout(io.StringIO()) as text:
            main(argv)
        value=json.loads(text.getvalue())
        self.assertEqual(value['update_budget'],188163)
        self.assertFalse(value['training_started'])
        self.assertEqual(value['weight_decay'],.01)
        self.assertEqual(before,training_output('D',20261030,'dropout010').exists())
        model.assert_not_called();trainer.assert_not_called();output.assert_not_called()
        # An artificial foreign manifest must fail before any model/output. The
        # actual expanded corpus and its validation files are never read.
        with temporary_directory() as td:
            p=Path(td)/'tenhou_data_5000';p.mkdir();(p/'dataset_manifest.json').write_text('{}','utf-8')
            with self.assertRaisesRegex(ValueError,'manifest SHA256'):
                main(argv[:-1]+[str(p)])

    def test_diagnostic_selection_keeps_independent_best_and_nll(self):
        inputs,y,k=fixture()
        metrics=score_batches(V6Policy(16,1,4),[(inputs,y,k)],torch.ones(12),'cpu')['report']
        selector=CheckpointSelection()
        rows=[]
        for primary,nll in [(.71,.8),(.74,.7),(.72,.6),(.74,.9)]:
            m=copy.deepcopy(metrics);m['discard_tile']['value']=primary;m['nll']=nll
            m['pure_discard_tile']['value']=.7  # no guarded best, always
            rows.append(m)
        for epoch,m in enumerate(rows,1):self.assertFalse(selector.consider(epoch,m))
        self.assertEqual(selector.primary_epoch,2)
        self.assertEqual(selector.nll_epoch,3)
        self.assertIsNone(selector.best_epoch)

    def test_custom_output_plan_and_existing_directory_protection(self):
        with temporary_directory() as td:
            destination = Path(td) / 'fresh'
            argv = ['--arm', 'D', '--seed', '20261030', '--recipe', 'new',
                    '--width', '256', '--layers', '8', '--heads', '8',
                    '--profile', 'dropout010', '--cache-mib', '0', '--output', str(destination)]
            sets = {'train': [{'samples': 1}], 'validation': [{'samples': 1}]}
            with patch('train_v6.corpus', return_value=(sets, np.ones(12))), \
                    patch('train_v6.make_model') as model, patch('train_v6.fit') as trainer, \
                    contextlib.redirect_stdout(io.StringIO()) as text:
                main(argv + ['--plan-only'])
            plan = json.loads(text.getvalue())
            self.assertEqual(plan['output'], str(destination.resolve()))
            self.assertEqual(plan['cache_mib'], 0)
            self.assertFalse(destination.exists())
            model.assert_not_called(); trainer.assert_not_called()
            destination.mkdir()
            marker = destination / 'preserve.txt'; marker.write_text('keep', encoding='utf-8')
            with patch('train_v6.corpus', return_value=(sets, np.ones(12))), \
                    patch('train_v6.make_model') as model, self.assertRaises(FileExistsError):
                main(argv)
            model.assert_not_called()
            self.assertEqual(marker.read_text('utf-8'), 'keep')
            with patch('train_v6.corpus') as data, contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                main(argv + ['--output', str(OUTPUT_ROOT.parent / 'outside')])
            data.assert_not_called()

    def test_real_fixture_lifecycle_retains_earlier_diagnostic_tensors(self):
        with temporary_directory() as td:
            root=Path(td);inputs,y,k,_=own_corpus(root)
            sets,weights=corpus(root,expected_sha=sha256(root/'dataset_manifest.json'))
            out=root/'run';out.mkdir()
            config=run_config('D',20261030,'dropout010');config.update(width=16,layers=1,heads=4)
            model=V6Policy(16,1,4,block_dropout=.1,riichi_head_dropout=.1)
            real_score=score_batches
            reports=[];states=[]
            def controlled_score(actor,batches,w,device):
                result=real_score(actor,batches,w,device)
                if len(reports)<3:
                    states.append({key:value.detach().cpu().clone() for key,value in actor.state_dict().items()})
                    index=len(reports)
                    m=result['report'];m['discard_tile']['value']=[.71,.74,.72][index]
                    m['nll']=[.8,.7,.6][index];m['pure_discard_tile']['value']=.7
                    reports.append(copy.deepcopy(m))
                return result
            with patch('train_v6.score_batches',side_effect=controlled_score),contextlib.redirect_stdout(io.StringIO()):
                result=fit(model,root=root,sets=sets,weights=weights,config=config,output=out,
                           device='cpu',cache=ShardCache(0),epochs=3)
            self.assertFalse((out/'best.pth').exists())
            for name,epoch in [('best_diagnostic_primary.pth',2),('best_diagnostic_nll.pth',3)]:
                loaded,meta=load_checkpoint(out/name,expected_format=FORMAT)
                self.assertEqual(meta['epoch'],epoch)
                self.assertEqual(meta['selected_updates'],epoch)
                self.assertEqual(meta['updates'],3)
                self.assertFalse(meta['training_complete'])
                self.assertFalse(meta['guardrails']['passed'])
                self.assertEqual(loaded.block_dropout,.1)
                for key,value in loaded.state_dict().items():
                    self.assertTrue(torch.equal(value,states[epoch-1][key]),key)
            self.assertEqual(result['selected_epoch'],3)
            self.assertEqual(result['diagnostic_checkpoints']['diagnostic_primary']['epoch'],2)
            self.assertEqual(result['diagnostic_checkpoints']['diagnostic_nll']['epoch'],3)

    def test_posthoc_rejects_regularization_profile_mismatch(self):
        report=dict(config=run_config('D',20261030,'dropout010'),training_complete=True,updates=188163)
        a=dict(config=run_config('A',20261030),training_complete=True,updates=188163)
        with self.assertRaisesRegex(ValueError,'regularization protocol'):posthoc(report,a)

    def test_guarded_best_remains_separate_from_diagnostic_best(self):
        # Controlled metric fixtures exercise saving/selection branches, not
        # claimed model accuracy. Every backward/save/load below is real.
        with temporary_directory() as td:
            root=Path(td);own_corpus(root)
            sets,weights=corpus(root,expected_sha=sha256(root/'dataset_manifest.json'))
            out=root/'run';out.mkdir()
            config=run_config('D',20261030,'dropout010');config.update(width=16,layers=1,heads=4)
            model=V6Policy(16,1,4,block_dropout=.1,riichi_head_dropout=.1)
            calls=[];first_state={}
            def controlled_score(actor,batches,w,device):
                result=score_batches(actor,batches,w,device)
                if not calls:
                    first_state.update({key:value.detach().cpu().clone() for key,value in actor.state_dict().items()})
                    m=result['report'];m['discard_tile']['value']=.74
                    m['discard_exact']['value']=.73;m['pure_discard_tile']['value']=.75
                    m['riichi']['decline_recall']['value']=.71
                    m['riichi']['recall']['value']=.91;m['riichi']['precision']['value']=.66
                elif len(calls)==1:
                    result['report']['pure_discard_tile']['value']=.7
                calls.append(True)
                return result
            with patch('train_v6.score_batches',side_effect=controlled_score),contextlib.redirect_stdout(io.StringIO()):
                result=fit(model,root=root,sets=sets,weights=weights,config=config,output=out,
                           device='cpu',cache=ShardCache(0),epochs=2)
            loaded,meta=load_checkpoint(out/'best.pth',expected_format=FORMAT)
            self.assertEqual(meta['epoch'],1)
            self.assertEqual(meta['selection'],'guarded_best')
            self.assertTrue(meta['guardrails']['passed'])
            self.assertFalse(meta['guardrails']['primary_target_met'])
            self.assertEqual(result['best_epoch'],1)
            for key,value in loaded.state_dict().items():self.assertTrue(torch.equal(value,first_state[key]))
            self.assertTrue((out/'best_diagnostic_primary.pth').exists())
            self.assertTrue((out/'best_diagnostic_nll.pth').exists())


if __name__=='__main__':unittest.main()
