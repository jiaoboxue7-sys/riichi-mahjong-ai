import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch

from ablation_policy import tensor_hash
from defensive_policy import encode_defensive
from diagnose_event_policy import load_case
from event_policy import inputs,sequence
import stop_gradient_policy as original
from train_stop_gradient import clip_and_step,policy_objective,risk_objective


def branch_module():
    spec=importlib.util.spec_from_file_location('isolated_branch_policy',Path('experiments/g1_gradient_branch/stop_gradient_policy.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class IsolatedGradientBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.branch=branch_module()
        v=load_case(433);x=encode_defensive(v);t,c=sequence(v);cls.inp=inputs([(x,t,c)])

    def target(self):
        n,a=self.inp[3].shape
        return dict(labels=torch.tensor([0]),kinds=torch.tensor([0]),risk=torch.ones(n,a,3),risk_mask=torch.ones(n,a,3,dtype=torch.bool))

    def test_explicit_route_transmits_only_when_enabled(self):
        t=torch.ones(2,3,requires_grad=True)
        self.assertFalse(self.branch.route_auxiliary_input(t,False).requires_grad)
        self.assertIs(self.branch.route_auxiliary_input(t,True),t)

    def test_branch_all_cells_initial_forward_bitwise_equal_root(self):
        root=original.matched_models(781);branch=self.branch.matched_models(781)
        for group in root:
            self.assertEqual(tensor_hash(root[group].state_dict()),tensor_hash(branch[group].state_dict()))
            with torch.no_grad():a=root[group].predict(*self.inp);b=branch[group].predict(*self.inp)
            for key in ('logits','risk_logits','actor_features'):self.assertTrue(torch.equal(a[key],b[key]),group+'/'+key)

    def test_one_adamw_step_and_routing_equal_original_for_G0_and_G1(self):
        root=original.matched_models(782);branch=self.branch.matched_models(782)
        for group in ('F0G0','F1G0','F1G1'):
            for m in (root[group],branch[group]):
                with torch.no_grad():m.actor[-1].weight.fill_(.2)
                opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0005,weight_decay=.01)
                out=m.predict(*self.inp);target=self.target()
                (policy_objective(out,target,self.inp,torch.ones(12))+risk_objective(out,target)).backward()
                clip_and_step(m,opt)
            self.assertEqual(tensor_hash(root[group].state_dict()),tensor_hash(branch[group].state_dict()),group)

    def test_branched_G1_checkpoint_reloads_with_unchanged_root_inference(self):
        model=self.branch.matched_models(783)['F1G1']
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path=Path(folder)/'g1.pth';self.branch.save(model,path,epoch=0)
            loaded=original.StopGradientAgent(checkpoint=path).model
            with torch.no_grad():a=model.predict(*self.inp);b=loaded.predict(*self.inp)
            for key in ('logits','risk_logits','actor_features'):self.assertTrue(torch.equal(a[key],b[key]))


FOLLOWUP=Path('strategy_followup_results')


@unittest.skipUnless((FOLLOWUP/'training_report.json').exists(),'Five-seed G1 replication not complete')
class FollowupMatchedTrainingTests(unittest.TestCase):
    def test_five_three_cell_training_pairs_and_actual_branch(self):
        p=json.loads((FOLLOWUP/'preregistration.json').read_text(encoding='utf-8'))
        r=json.loads((FOLLOWUP/'training_report.json').read_text(encoding='utf-8'))
        self.assertTrue(r['completed']);self.assertEqual(len(r['models']),15)
        self.assertEqual(len(r['training_seeds']),5)
        self.assertTrue(r['all_three_cells_matched_per_seed'])
        for seed in r['training_seeds']:
            rows=[r['models'][f'{seed}_{g}'] for g in ('F0G0','F1G0','F1G1')]
            self.assertEqual(len({x['changes']['batch_digest'] for x in rows}),1)
            self.assertEqual(len({x['changes']['steps'] for x in rows}),1)
            self.assertEqual(len({json.dumps(x['config']['runtime'],sort_keys=True) for x in rows}),1)
            self.assertEqual({x['config']['initial_full_hashes'][x['group']] for x in rows},{p['expected_initial_parameter_hashes'][str(seed)]})
            context=json.loads((FOLLOWUP/'runs'/str(seed)/'branch_import_context.json').read_text(encoding='utf-8'))
            self.assertEqual(context['git_commit'],p['branch_commit'])
            for x in rows:
                self.assertTrue(x['changes']['base_unchanged']);self.assertTrue(x['changes']['provider_unchanged'])


@unittest.skipUnless((FOLLOWUP/'g1_replication/match_audit.json').exists(),'Both follow-up match audits not complete')
class FollowupMatchAuditTests(unittest.TestCase):
    def test_both_cohorts_balanced_exact_replayed_and_disjoint(self):
        seen=set();total=0
        for cohort,count in [('frozen_confirmation',3584),('g1_replication',8192)]:
            folder=FOLLOWUP/cohort;p=json.loads((folder/'preregistration.json').read_text(encoding='utf-8'))
            d=json.loads((folder/'match_audit.json').read_text(encoding='utf-8'))
            self.assertEqual(d['exact_replays_verified'],count);total+=count
            self.assertEqual(d['layout_audit']['cross_seed_reused_start_layouts'],0)
            self.assertFalse(seen&set(p['evaluation_seeds']));seen.update(p['evaluation_seeds'])
            expected={(s,seat,style) for s in p['evaluation_seeds'] for seat in range(4) for style in p['styles']}
            for key in [*p['models'],'defensive']:
                rows=[e for e in d['trace_audit'] if e['key']==key]
                self.assertEqual(len(rows),len(expected))
                self.assertEqual({(e['seed'],e['seat'],e['style']) for e in rows},expected)
        self.assertEqual(total,11776)

    def test_gradients_and_raw_provider_verified_for_every_trained_model(self):
        for cohort,n in [('frozen_confirmation',6),('g1_replication',15)]:
            r=json.loads((FOLLOWUP/cohort/'regression_report.json').read_text(encoding='utf-8'))
            self.assertTrue(r['completed']);self.assertEqual(r['models_reloaded'],n)
            self.assertTrue(r['provider_raw_logits_bitwise_identical'])
            self.assertTrue(r['all_weights_unchanged_during_regression'])
            for key,route in r['gradient_routes'].items():
                self.assertEqual(route['risk_to_shared'],key.endswith('G1'))
                self.assertFalse(route['actor_to_provider']);self.assertFalse(route['actor_to_aux_head'])


if __name__=='__main__':unittest.main()
