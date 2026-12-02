import contextlib
import io
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluate_v6 import score_batches, summarize, guardrails, posthoc
from tenhou_pipeline import ShardCache, array_batches
from train_v6 import CheckpointSelection, fit
from v4_statistics import sha256, validate_predictions
from v6_common import corpus, MANIFEST_SHA, new_output, run_config, epoch_updates, training_batches
from v6_policy import make_model
from tests.test_v6_policy import fixture, temporary_directory


def own_corpus(root):
    inputs, labels, kinds = fixture()
    (root/'shards').mkdir()
    records=[]
    for i, split in enumerate(('train','validation')):
        a,m=inputs[2:]
        counts=m.sum(-1).numpy()
        identifier=f'2026010{i+1}-fixture'
        path=root/'shards'/f'{identifier}.npz'
        np.savez_compressed(path,tiles=inputs[0].numpy(),global_state=inputs[1].numpy(),
            actions=a[m].numpy(),offsets=np.r_[0,counts.cumsum()],labels=labels.numpy(),kinds=kinds.numpy())
        from full_policy import KINDS
        from collections import Counter
        records.append(dict(id=identifier,split=split,samples=len(labels),shard_sha256=sha256(path),
                            label_counts=dict(Counter(KINDS[int(k)] for k in kinds))))
    manifest=dict(schema='tenhou-observable-decisions-v1',games=records,
                  date_split={'20260101':'train','20260102':'validation'})
    (root/'dataset_manifest.json').write_text(json.dumps(manifest),'utf-8')
    return inputs,labels,kinds,manifest


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_actual_choice_other_predictions_stay_in_denominators(self):
        inputs,labels,kinds=fixture()
        model=make_model('new',16,1,4)
        scored=score_batches(model,[(inputs,labels,kinds)],torch.ones(12,dtype=torch.float64),'cpu')
        p=scored['predictions']
        # Force final selections to other actions. The evaluator must not repair them.
        p['pred_kind'][:]=8
        p['exact'][:]=False
        p['pred_index'][:]=0
        report=summarize(p)
        self.assertEqual(report['discard_tile']['numerator'],0)
        self.assertEqual(report['discard_tile']['denominator'],4)
        self.assertEqual(report['riichi']['matrix'],[[0,0,1],[0,0,1]])
        self.assertEqual(report['riichi']['other_human_count'],2)
        self.assertEqual(report['response']['matrix'],[[0,0,0,1],[0,0,0,0],[0,0,0,1]])
        self.assertEqual(report['response']['human_other_count'],1)  # true ron retained separately
        self.assertEqual(report['response']['by_class']['chi']['recall']['denominator'],1)
        self.assertEqual(report['response']['macro_f1'],0.)
        self.assertIsNone(report['riichi']['precision']['value'])
        self.assertIn('auxiliary_sigmoid_mean',report['opportunity'])
        self.assertIn('final_softmax_riichi_mean',report['opportunity'])

    def test_guarded_selection_and_primary_target_is_not_a_training_guard(self):
        inputs,y,k=fixture()
        r=score_batches(make_model('new',16,1,4),[(inputs,y,k)],torch.ones(12),'cpu')['report']
        selector=CheckpointSelection()
        self.assertFalse(selector.consider(1,r))
        self.assertIsNone(selector.best_epoch)
        r['discard_exact']['value']=.73
        r['pure_discard_tile']['value']=.75
        r['discard_tile']['value']=.74  # below acceptance target, still may select best
        r['riichi']['decline_recall']['value']=.71
        r['riichi']['recall']['value']=.92
        r['riichi']['precision']['value']=.66
        self.assertTrue(selector.consider(2,r))
        self.assertFalse(guardrails(r)['primary_target_met'])
        self.assertFalse(selector.consider(3,r))
        r['discard_nll']-=.1
        self.assertTrue(selector.consider(4,r))
        self.assertEqual(selector.best_epoch,4)
        with self.assertRaises(ValueError): posthoc({'evaluation':r},None)
        with self.assertRaises(ValueError): posthoc({'evaluation':r},{'config':{'arm':'A'},'evaluation':r})

    def test_posthoc_requires_matching_A_and_target_coupling_counterexample(self):
        from evaluate_v6 import ratio
        inputs,y,k=fixture()
        metrics=score_batches(make_model('new',16,1,4),[(inputs,y,k)],torch.ones(12),'cpu')['report']
        metrics['discard_exact']=ratio(22100,30446)
        metrics['pure_discard_tile']=ratio(22000,29445)
        metrics['discard_tile']=ratio(22700,30446)
        metrics['riichi'].update(recall=ratio(467,467),precision=ratio(467,710),decline_recall=ratio(569,812))
        self.assertTrue(guardrails(metrics)['passed'])
        own=dict(config=run_config('D',20261030),training_complete=True,updates=188163,evaluation=metrics)
        a=dict(config=run_config('A',20261030),training_complete=True,updates=188163,evaluation=metrics)
        self.assertTrue(posthoc(own,a)['accepted'])
        a['config']['seed']=20261031
        with self.assertRaises(ValueError): posthoc(own,a)
        a['config']['seed']=20261030; a['updates']-=1
        with self.assertRaises(ValueError): posthoc(own,a)

    def test_manifest_hash_shard_hash_and_array_plan_fairness(self):
        with temporary_directory() as td:
            root=Path(td)
            own_corpus(root)
            with self.assertRaises(ValueError): corpus(root)
            sets,weights=corpus(root,expected_sha=sha256(root/'dataset_manifest.json'))
            for epoch in (1,2):
                # Every arm shares exactly this function, independent of capacity/recipe.
                a=list(training_batches(root,sets['train'],71,epoch,ShardCache(0)))
                b=list(training_batches(root,sets['train'],71,epoch,ShardCache(0)))
                self.assertEqual(len(a),epoch_updates(sets['train'],71,epoch))
                for aa,bb in zip(a,b):
                    for x,y in zip(aa[0],bb[0]): self.assertTrue(torch.equal(x,y))
                    self.assertTrue(torch.equal(aa[1],bb[1]))
            path=root/'shards'/(sets['train'][0]['id']+'.npz')
            path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'checksum'): list(array_batches(root,sets['train']))

    def test_trainer_fixture_lifecycle_with_no_guarded_best(self):
        with temporary_directory() as td:
            root=Path(td)
            own_corpus(root)
            sets,weights=corpus(root,expected_sha=sha256(root/'dataset_manifest.json'))
            output=root/'output'; output.mkdir()
            config=run_config('B',20261030); config.update(width=16,layers=1,heads=4)
            torch.manual_seed(93)
            with contextlib.redirect_stdout(io.StringIO()):
                report=fit(make_model('new',16,1,4),root=root,sets=sets,weights=weights,
                    config=config,output=output,device='cpu',cache=ShardCache(0),epochs=1)
            self.assertFalse(report['training_complete'])
            self.assertEqual(report['updates'],1)
            self.assertIsNone(report['best_epoch'])
            self.assertFalse((output/'best.pth').exists())
            for filename in ('last.pth','history.json','config.json','report.json','predictions.npz','best_diagnostic.json'):
                self.assertTrue((output/filename).exists())
            with np.load(output/'predictions.npz',allow_pickle=False) as predictions:
                meta=validate_predictions(predictions)
                self.assertEqual(meta['schema'],'tenhou-predictions-v2')
                self.assertEqual(len(predictions['candidate_sha']),10)

    def test_output_existing_or_outside_run_root_refused(self):
        with self.assertRaises(ValueError): new_output(Path(__file__).resolve().parent/'must_not_create')
        from v6_common import OUTPUT_ROOT
        with tempfile.TemporaryDirectory(dir=OUTPUT_ROOT/'tmp') as td:
            with self.assertRaises(FileExistsError): new_output(td)


if __name__=='__main__': unittest.main()
