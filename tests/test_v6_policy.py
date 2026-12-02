"""Artificial candidates only: no RiichiEnv instances or matches."""
import copy
from dataclasses import replace
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch

from env_adapter import Candidate
from full_policy import (Encoded, FullGamePolicy, FullPolicyAgent, action_features,
                         collate, encode, save_policy, FORMAT as V1)
from train_tenhou_imitation import permute_suits
from v6_policy import (FEATURE_V1, FEATURE_V2, FORMAT, V6Policy, derive_actions,
                       windows, forward_policy, merge_logits, load_checkpoint,
                       save_checkpoint, make_model, parameter_counts)
from v6_losses import supervision, denominators, numerators, normalized_loss, optimizer_update
from v6_common import OUTPUT_ROOT


def temporary_directory():
    root = OUTPUT_ROOT / 'tmp'
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


def fixture():
    """Unequal branch supports, red/normal and drawn/hand discards, 2 chi methods."""
    d0 = Candidate('discard', 16, ())
    d1 = Candidate('discard', 17, ())
    d2 = Candidate('discard', 36, ())
    r = Candidate('riichi', 17, ())
    kan, tsumo = Candidate('ankan', 4, (4, 5, 6, 7)), Candidate('tsumo', None, ())
    chi = Candidate('chi', 8, (0, 4))
    chi2 = Candidate('chi', 8, (4, 12))
    pon, pas, ron = Candidate('pon', 8, (9, 10)), Candidate('pass', None, ()), Candidate('ron', None, ())
    options = [(d0, d1, d2, r, kan, tsumo), (d0, d1, r), (d0, r, kan), (d0, r, tsumo),
               (d1,), (d0, d1, d2), (chi, chi2, pon, pas, ron), (chi, chi2, pon, pas, ron),
               (chi, pas), (d0, d1)]
    labels = torch.tensor([1, 2, 2, 2, 0, 0, 3, 4, 0, 1])
    rng = np.random.default_rng(81)
    items = [Encoded(rng.random((34, 20), dtype=np.float32),
                     np.zeros(32, dtype=np.float32),
                     np.stack([action_features(x, 17) for x in group]), ()) for group in options]
    items[-1].global_state[4] = 1  # already riichi; candidate availability owns the opportunity
    inputs = collate(items)
    kinds = inputs[2][torch.arange(len(labels)), labels, :12].argmax(-1)
    return inputs, labels, kinds


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_windows_label_isolation_padding_and_other_human_choices(self):
        inputs, labels, _ = fixture()
        actions, mask = inputs[2:]
        upgraded, present = derive_actions(actions, mask, source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        before = upgraded.clone()
        subsets, kinds = supervision(actions, mask, labels)
        changed_labels = labels.clone(); changed_labels[0] = 3
        second, _ = derive_actions(actions, mask, source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        self.assertTrue(torch.equal(before, second))
        self.assertEqual(subsets['riichi'].tolist(), [True, True, False, False, False, False, False, False, False, False])
        self.assertEqual(subsets['call'].tolist(), [False]*6 + [True, True, True, False])
        self.assertEqual(int(kinds[7]), 4)  # true ron retained, never relabelled pass
        self.assertEqual(float(upgraded[0, 0, 85]), 1.)
        self.assertEqual(float(upgraded[0, 3, 85]), 0.)
        self.assertFalse(upgraded[~mask].any())
        self.assertFalse(present[4, 5])
        self.assertFalse(upgraded[-1, :, 85].any())

    def test_no_privileged_observable_input(self):
        v = SimpleNamespace(player_id=0, hand=(0, 16, 17), counts=(1,0,0,0,2)+(0,)*29,
            candidates=(Candidate('discard', 16, ()), Candidate('discard', 17, ())), drawn_tile=17,
            scores=(25000,)*4, discards=((),)*4, melds=((),)*4, dora_indicators=(),
            riichi_declared=(False,)*4, oya=0, round_wind=0, honba=0, riichi_sticks=0,
            opponent_hands=(1,2), future_wall=(3,4), true_choice=0)
        a = encode(v)
        v.opponent_hands=(99,); v.future_wall=(98,); v.true_choice=1
        b = encode(v)
        for key in ('tiles', 'global_state', 'actions'):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        self.assertEqual(len(a.indices), 2)

    def test_exact_merge_and_inference_uses_final_choice(self):
        inputs, _, _ = fixture()
        a, m = inputs[2:]
        a, _ = derive_actions(a, m, source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        base = torch.arange(m.numel(), dtype=torch.float32).reshape(m.shape)
        r = torch.full((len(m),), 2.)
        final = merge_logits(base, r, a, m, schema=FEATURE_V2)
        self.assertEqual(float(final[0, 0] - base[0, 0]), -1.)
        self.assertEqual(float(final[0, 3] - base[0, 3]), 1.)
        for col in (4, 5):
            self.assertEqual(float(final[0, col]), float(base[0, col]))
        self.assertEqual(float(final[4, 0]), float(base[4, 0]))
        self.assertTrue(torch.isneginf(final[~m]).all())
        model = V6Policy(16, 1, 4)
        with torch.no_grad():
            for parameter in model.parameters(): parameter.zero_()
            model.riichi_head[-1].bias.fill_(4)
        b, f, r = forward_policy(model, inputs)
        self.assertEqual(int(b[0].argmax()), 0)
        self.assertEqual(int(f[0].argmax()), 3)

    def test_softmax_aggregate_is_exponential_and_not_sum_of_logits(self):
        a=torch.zeros(1,14,85)
        a[0,:13,0]=1; a[0,13,5]=1
        m=torch.ones(1,14,dtype=torch.bool)
        upgraded,_=derive_actions(a,m,source_schema=FEATURE_V1,target_schema=FEATURE_V2)
        final=merge_logits(torch.zeros(1,14),torch.ones(1),upgraded,m,schema=FEATURE_V2)
        probability=final.double().softmax(-1)[0,13]
        self.assertAlmostEqual(float(probability),float(np.exp(1)/(13+np.exp(1))),places=12)
        log_odds_before=np.log((1/14)/(13/14))
        log_odds_after=float(torch.log(probability/(1-probability)))
        self.assertAlmostEqual(log_odds_after-log_odds_before,1.,places=12)

    def test_padding_candidate_reordering_and_suit_transforms(self):
        inputs, labels, _ = fixture()
        model = V6Policy(16, 2, 4).eval()
        _, original, _ = forward_policy(model, inputs)
        a = torch.cat((inputs[2], torch.full((10, 3, 85), float('nan'))), 1)
        m = torch.cat((inputs[3], torch.zeros(10, 3, dtype=torch.bool)), 1)
        _, padded, _ = forward_policy(model, (*inputs[:2], a, m))
        torch.testing.assert_close(original, padded[:, :original.shape[1]], rtol=1e-6, atol=1e-6)
        order = torch.arange(inputs[2].shape[1] - 1, -1, -1)
        _, reordered, _ = forward_policy(model, (*inputs[:2], inputs[2][:, order], inputs[3][:, order]))
        torch.testing.assert_close(original[:, order], reordered)
        newlabels = inputs[2].shape[1] - 1 - labels
        _, k1 = supervision(inputs[2], inputs[3], labels)
        _, k2 = supervision(inputs[2][:, order], inputs[3][:, order], newlabels)
        self.assertTrue(torch.equal(k1, k2))
        changed = permute_suits(inputs, [2,0,1])
        restored = permute_suits(changed, [1,2,0])
        for x, y in zip(inputs, restored): self.assertTrue(torch.equal(x, y))
        aa, pp = derive_actions(inputs[2], inputs[3], source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        bb, qq = derive_actions(changed[2], changed[3], source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        self.assertTrue(torch.equal(aa[:,:,85], bb[:,:,85]))
        self.assertTrue(torch.equal(pp, qq))
        transformed_v2 = permute_suits((*inputs[:2], aa, inputs[3]), [2,0,1])[2]
        self.assertTrue(torch.equal(transformed_v2, bb))
        self.assertTrue(torch.equal(inputs[2][torch.arange(len(labels)),labels,81:85],
                                    changed[2][torch.arange(len(labels)),labels,81:85]))
        # Suit-dependent tile identity may change predictions; candidate identity/labels do not.

    def test_invalid_schemas_dimensions_heads_masks_and_nonfinite(self):
        inputs, _, _ = fixture()
        for w, l, h in [(0,1,4),(16,0,4),(16,1,3),(16,1,0)]:
            with self.assertRaises(ValueError): V6Policy(w,l,h)
        model = V6Policy(16,1,4)
        with self.assertRaises(ValueError): model(*inputs)  # 85 cannot silently enter v2
        a, _ = derive_actions(inputs[2], inputs[3], source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        with self.assertRaises(ValueError):
            derive_actions(a, inputs[3], source_schema=FEATURE_V2, target_schema=FEATURE_V2)
        for bad in (torch.zeros_like(inputs[3]), inputs[3].float()):
            with self.assertRaises(ValueError): windows(inputs[2], bad, schema=FEATURE_V1)
        bad = inputs[2].clone(); bad[0,0,0] = float('nan')
        with self.assertRaises(ValueError): forward_policy(model, (*inputs[:2],bad,inputs[3]))
        bad_a = a.clone(); bad_a[0,0,85] = 0
        with self.assertRaises(ValueError): model(*inputs[:2],bad_a,inputs[3])
        with self.assertRaises(ValueError): model(inputs[0][:,:,:19],inputs[1],a,inputs[3])

    def test_checkpoint_roundtrip_old_regression_and_schema_hash_errors(self):
        inputs, _, _ = fixture()
        with temporary_directory() as td:
            path, oldpath = Path(td)/'v2.pth', Path(td)/'v1.pth'
            model = V6Policy(16,2,4).eval()
            save_checkpoint(model,path,epoch=1)
            restored, meta = load_checkpoint(path,expected_format=FORMAT)
            for a,b in zip(forward_policy(model,inputs),forward_policy(restored,inputs)):
                self.assertTrue(torch.equal(a,b))
            self.assertEqual(meta['action_size'],86)
            old = FullGamePolicy(16,True,2,4).eval()
            save_policy(old,oldpath)
            loaded,_ = load_checkpoint(oldpath,expected_format=V1)
            self.assertTrue(torch.equal(old(*inputs)[0],loaded(*inputs)[0]))
            self.assertTrue(torch.equal(old(*inputs)[0],FullPolicyAgent(checkpoint=oldpath).model(*inputs)[0]))
            for target,schema in ((path,V1),(oldpath,FORMAT)):
                with self.assertRaises(ValueError): load_checkpoint(target,expected_format=schema)
            with self.assertRaises(ValueError): load_checkpoint(path,expected_format=FORMAT,expected_sha256='0'*64)
            bad = torch.load(path,weights_only=True); bad['action_size']=85; torch.save(bad,path)
            with self.assertRaises(ValueError): load_checkpoint(path,expected_format=FORMAT)

    def test_fixed_eight_layer_structure_and_parameter_accounting(self):
        model = V6Policy()
        self.assertEqual(parameter_counts(model),dict(total=4728066,optimizer=4728066,critic='absent'))
        self.assertEqual(len(model.block),8)
        for block in model.block:
            self.assertEqual(block.attention.num_heads,8)
            self.assertEqual(block.attention.head_dim,32)
            self.assertEqual(block.feedforward[0].out_features,512)
            self.assertEqual(block.dropout.p,0.)
        old=make_model('old',128,4,4)
        self.assertEqual(parameter_counts(old)['total'],669058)
        self.assertEqual(parameter_counts(old)['optimizer'],636033)


class LossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_formula_empty_subsets_and_extreme_finite_logits(self):
        inputs, labels, _ = fixture()
        actions,mask=inputs[2:]
        logits=torch.zeros(mask.shape,requires_grad=True)
        r=torch.zeros(len(mask),requires_grad=True)
        weights=torch.arange(1,13,dtype=torch.float64)
        sums=numerators(logits,r,actions,mask,labels,recipe='new',weights=weights)
        counts=denominators(actions,mask,labels,'new',weights)
        manual=sums['all']/10+.5*sums['discard']/4+.25*sums['riichi']/2+.25*sums['call']/3
        torch.testing.assert_close(normalized_loss(sums,counts,'new'),manual)
        i=4
        empty=numerators(logits[i:i+1],r[i:i+1],actions[i:i+1],mask[i:i+1],labels[i:i+1],recipe='new',weights=weights)
        self.assertEqual(float(empty['riichi'].detach()),0.)
        self.assertEqual(float(empty['call'].detach()),0.)
        extreme=logits.detach().clone(); extreme[:,0]=3e38
        terms=numerators(extreme,r,actions,mask,labels,recipe='new',weights=weights)
        self.assertTrue(torch.isfinite(normalized_loss(terms,counts,'new')))
        for value in (float('nan'),float('inf'),-float('inf')):
            bad=logits.detach().clone(); bad[0,0]=value
            with self.assertRaises(ValueError): numerators(bad,r,actions,mask,labels,recipe='new',weights=weights)

    def test_invalid_labels_and_ron_kept_in_call_loss(self):
        inputs,labels,_=fixture(); a,m=inputs[2:]
        for label in (labels.float(),labels-20,labels+20):
            with self.assertRaises(ValueError): supervision(a,m,label)
        bad=labels.clone(); bad[4]=1
        with self.assertRaises(ValueError): supervision(a,m,bad)
        logits=torch.zeros(m.shape,requires_grad=True); r=torch.zeros(len(m),requires_grad=True)
        sums=numerators(logits,r,a,m,labels,recipe='new',weights=torch.ones(12))
        sums['call'].backward()
        self.assertLess(float(logits.grad[7,4]),0.)  # true ron receives positive training signal

    def test_full_vs_accumulated_update_unequal_subsets_and_tail(self):
        inputs,labels,_=fixture()
        large=tuple(x.repeat((26,)+(1,)*(x.ndim-1)) for x in inputs)
        large_labels=labels.repeat(26)
        for recipe in ('old','new'):
            for n in (10,7,1,256,259):
                with self.subTest(recipe=recipe,n=n):
                    torch.manual_seed(92)
                    model=make_model(recipe,16,1,4)
                    other=copy.deepcopy(model)
                    # SGD makes gradient differences directly observable; same clip behavior.
                    opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.01)
                    opt2=torch.optim.SGD([p for p in other.parameters() if p.requires_grad],lr=.01)
                    batch=tuple(x[:n] for x in large)
                    y=large_labels[:n]
                    kw=dict(recipe=recipe,weights=torch.linspace(1,5,12,dtype=torch.float64))
                    one=optimizer_update(model,opt,batch,y,micro_size=n,**kw)
                    two=optimizer_update(other,opt2,batch,y,micro_size=64 if n>=256 else 3,**kw)
                    self.assertEqual(one['counts'],two['counts'])
                    for p,q in zip(model.parameters(),other.parameters()):
                        torch.testing.assert_close(p,q,rtol=2e-5,atol=2e-7)
                        if p.grad is not None: torch.testing.assert_close(p.grad,q.grad,rtol=5e-4,atol=2e-6)
                    if recipe=='old': self.assertTrue(all(p.grad is None for p in model.critic.parameters()))

    def test_one_clip_step_schedule_and_unlabelled_other_window_bias(self):
        inputs,y,_=fixture()
        model=make_model('new',16,1,4)
        opt=torch.optim.SGD(model.parameters(),lr=.01)
        scheduler=SimpleNamespace(step=Mock())
        with patch('torch.nn.utils.clip_grad_norm_',wraps=torch.nn.utils.clip_grad_norm_) as clip, \
                patch.object(opt,'step',wraps=opt.step) as step:
            optimizer_update(model,opt,inputs,y,recipe='new',weights=torch.ones(12),micro_size=3,scheduler=scheduler)
        self.assertEqual(clip.call_count,1)
        self.assertEqual(step.call_count,1)
        self.assertEqual(scheduler.step.call_count,1)
        a,m=inputs[2:]
        upgraded,_=derive_actions(a,m,source_schema=FEATURE_V1,target_schema=FEATURE_V2)
        r=torch.ones(len(y),requires_grad=True)
        final=merge_logits(torch.zeros(m.shape),r,upgraded,m,schema=FEATURE_V2)
        terms=numerators(final,r,a,m,y,recipe='new',weights=torch.ones(12))
        bce_grad=torch.autograd.grad(terms['riichi'],r,retain_graph=True)[0]
        full_grad=torch.autograd.grad(terms['all'],r)[0]
        self.assertEqual(float(bce_grad[2]),0.)  # human kan: no BCE
        self.assertNotEqual(float(full_grad[2]),0.)  # bias still participates in action CE


if __name__=='__main__': unittest.main()
