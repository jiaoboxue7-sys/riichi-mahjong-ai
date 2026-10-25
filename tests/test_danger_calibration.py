import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ablation_policy import AblationAgent, tensor_hash
from danger_calibration import Calibrator, CalibrationAgent, FORMAT, fit_isotonic, fit_platt, sha
from defensive_policy import encode_defensive
from diagnose_event_policy import load_case
from event_policy import sequence, inputs
from run_danger_calibration import fit_validation
from evaluate_calibration import paired_delta
from evaluate_ablation import aggregate
from evaluate_independent_calibration import audit_round_reuse


def artifact(method, params):
    return dict(format=FORMAT,method=method,parameters=params,fit_split='validation',
                fit_game_ids=['toy-validation'],checkpoint_sha256=sha('ablation_results/B/last.pth'))


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_pava_pools_violations_and_ties(self):
        result=fit_isotonic([.1,.2,.2,.3,.4],[0,1,0,0,1])
        cal=Calibrator(artifact('isotonic',result))
        # Tied .2 and descending .3 pool to (1+0+0)/3.
        self.assertAlmostEqual(np.interp(.2,result['x'],result['y']),1/3)
        self.assertAlmostEqual(np.interp(.3,result['x'],result['y']),1/3)
        z=torch.linspace(-20,20,1000)
        p=cal.transform(z)
        self.assertTrue(bool((p[1:]>=p[:-1]).all()))
        self.assertEqual(float(p[0]),0.)
        self.assertEqual(float(p[-1]),1.)

    def test_platt_recovers_known_positive_affine_logit_mapping(self):
        # At each tied logit, exact empirical frequency is sigmoid(2*z-.4).
        z=np.array([-1.,0.,1.]);counts=np.array([100000]*3)
        successes=np.round(counts/(1+np.exp(-(2*z-.4)))).astype(int)
        logits=np.repeat(z,counts)
        labels=np.concatenate([np.r_[np.ones(k),np.zeros(n-k)] for n,k in zip(counts,successes)])
        fit=fit_platt(logits,labels)
        self.assertAlmostEqual(fit['a'],2.,places=3)
        self.assertAlmostEqual(fit['b'],-.4,places=3)

    def test_reject_test_fitting_and_artifact_binding(self):
        with self.assertRaisesRegex(ValueError,'validation'):
            fit_validation({},[dict(split='test')],'model','dataset')
        art=artifact('platt',dict(a=1.,b=0.))
        with self.assertRaisesRegex(ValueError,'different checkpoint'):
            Calibrator(art,checkpoint_sha256='wrong')
        with self.assertRaisesRegex(ValueError,'mode/file'):
            Calibrator(art,mode='isotonic')
        art['parameters']['a']=-1
        with self.assertRaisesRegex(ValueError,'positive'):
            Calibrator(art)

    def test_frozen_raw_logits_and_only_actor_probability_features_change(self):
        model=AblationAgent(checkpoint='ablation_results/B/last.pth').model
        before=tensor_hash(model.state_dict())
        v=load_case(528);x=encode_defensive(v);t,c=sequence(v);inp=inputs([(x,t,c)])
        with torch.inference_mode():reference=model.predict(*inp)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            for mode,params in [('platt',dict(a=.7,b=-.8)),('isotonic',dict(x=[0.,1.],y=[.001,.2]))]:
                path=Path(folder)/(mode+'.json');path.write_text(json.dumps(artifact(mode,params)))
                agent=CalibrationAgent(mode=mode,calibrator=path,audit=True)
                out=agent.model.predict(*inp)
                self.assertTrue(torch.equal(reference['risk_logits'],out['risk_logits']))
                self.assertTrue(torch.equal(reference['loss_scaled'],out['loss_scaled']))
                original,changed=agent.model.audit_features
                self.assertTrue(torch.equal(original[:,:,:195],changed[:,:,:195]))
                self.assertFalse(torch.equal(original[:,:,195:],changed[:,:,195:]))
                self.assertTrue(torch.equal(changed[:,:,195:198],out['risk_probabilities']*inp[2][:,:,0:1]))
                self.assertTrue(torch.equal(changed[:,:,198:],changed[:,:,195:198]*out['loss_scaled']))
                self.assertTrue(all(not p.requires_grad for p in agent.model.network.parameters()))
                self.assertEqual(before,tensor_hash(agent.model.network.state_dict()))
                self.assertTrue(bool(inp[3][0,out['logits'][0].argmax()]))
                self.assertFalse(agent.model.network.actor._forward_pre_hooks)
        raw=CalibrationAgent(audit=True).model.predict(*inp)
        self.assertTrue(torch.equal(reference['logits'],raw['logits']))
        self.assertEqual(before,tensor_hash(model.state_dict()))

    def test_artifact_roundtrip_preserves_probabilities(self):
        art=artifact('isotonic',fit_isotonic([.01,.05,.2,.6],[0,0,1,0]))
        z=torch.tensor([-100.,-2.,0.,100.])
        expected=Calibrator(art).transform(z)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path=Path(folder)/'cal.json';path.write_text(json.dumps(art))
            self.assertTrue(torch.equal(expected,Calibrator.load(path).transform(z)))

    def test_fresh_seed_bootstrap_and_mismatched_pair_rejection(self):
        def rows(shift):
            return [dict(seed=s,seat=p,style='toy',rounds=p+8,wins=1+shift,deal_ins=1,
                rank=3-shift,score=25000,riichi_rounds=0,post_riichi_deal_in_rounds=0,
                deal_in_payments=[],win_receipts=[],round_point_changes=[])
                for s in range(91020000,91020008) for p in range(4)]
        a,b=aggregate(rows(1)),aggregate(rows(0))
        self.assertEqual(paired_delta(a,b,'mean_rank')['seed_cluster_95_interval'],[-1.,-1.])
        self.assertAlmostEqual(paired_delta(a,b,'win_rate')['difference'],4/38)
        self.assertEqual(paired_delta(a,b,'last_rate')['seed_cluster_95_interval'],[0.,0.])
        b['matches_detail'][0]['seed']=123
        with self.assertRaisesRegex(ValueError,'exactly matched'):
            paired_delta(a,b,'mean_rank')

    def test_round_layout_audit_detects_rotated_cross_seed_reuse(self):
        start=dict(type='start_kyoku',tehais=[['1m'],['2p'],['3s'],['E']],dora_marker='P')
        rotated=dict(start,tehais=start['tehais'][1:]+start['tehais'][:1])
        same_seed=audit_round_reuse([(10,[start]),(10,[rotated])])
        self.assertEqual(same_seed['cross_seed_reused_start_layouts'],0)
        cross_seed=audit_round_reuse([(10,[start]),(11,[rotated])])
        self.assertEqual(cross_seed['cross_seed_reused_start_layouts'],1)
        self.assertEqual(cross_seed['duplicates'][0]['seeds'],[10,11])


if __name__=='__main__':unittest.main()
