import dataclasses
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ablation_policy import AblationAgent, SPECS, matched_models, save, tensor_hash
from defensive_policy import encode_defensive
from diagnose_event_policy import load_case
from event_policy import EventPolicy, inputs, sequence
from train_ablation import objective


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.models = matched_models(123)
        cls.view = load_case(528)
        x = encode_defensive(cls.view); t, c = sequence(cls.view)
        cls.inp = inputs([(x, t, c)])

    def test_common_initialization_and_frozen_base(self):
        state = self.models['C'].state_dict()
        base_hash = tensor_hash(self.models['C'].base.state_dict())
        for model in self.models.values():
            self.assertEqual(tensor_hash(model.base.state_dict()), base_hash)
            self.assertFalse(any(p.requires_grad for p in model.base.parameters()))
            for name in ('actor.0.weight', 'actor.2.weight', 'state.0.weight', 'board.0.weight', 'danger.0.weight'):
                self.assertTrue(torch.equal(model.state_dict()[name], state[name]))

    def test_all_initial_policies_equal_baseline(self):
        with torch.inference_mode():
            baseline = self.models['C'].base(*self.inp[:4])[0]
            for model in self.models.values():
                self.assertTrue(torch.equal(model.predict(*self.inp)['logits'], baseline))

    def test_matched_full_model_matches_original_forward(self):
        model = self.models['C']
        reference = EventPolicy(); reference.load_state_dict(model.state_dict())
        with torch.inference_mode():
            a = reference.predict(*self.inp); b = model.predict(*self.inp)
        for name in a: self.assertTrue(torch.equal(a[name], b[name]), name)

    def test_pool_is_order_invariant_but_gru_and_flat_are_not(self):
        tiles, _, _, _, tokens, _ = self.inp
        changed = tokens.clone(); n = int((tokens[0, :, 0] != 0).sum())
        changed[0, :n] = tokens[0, :n].flip(0)
        with torch.inference_mode():
            for variant in ('H0', 'H', 'D', 'P'):
                model = self.models[variant]
                a = model.encode_history(tiles, tokens); b = model.encode_history(tiles, changed)
                if variant in ('H0','P'): self.assertTrue(torch.allclose(a,b,atol=1e-6))
                else: self.assertFalse(torch.allclose(a,b,atol=1e-6))

    def test_padding_contents_have_no_effect(self):
        tiles, _, _, _, tokens, _ = self.inp
        tokens = tokens.clone(); tokens[:, 4:, 0] = 0
        changed = tokens.clone(); changed[:, 4:, 1:] = 1
        with torch.inference_mode():
            for model in self.models.values():
                self.assertTrue(torch.allclose(model.encode_history(tiles,tokens),
                                               model.encode_history(tiles,changed),atol=1e-6))

    def test_disabled_head_parameters_cannot_affect_policy(self):
        models = matched_models(222, ['H','A','B','R'])
        with torch.inference_mode():
            for model in models.values():
                # Exercise the residual, rather than its deliberately zero init.
                model.actor[-1].weight.fill_(.1)
                before = model.predict(*self.inp)['logits']
                for enabled, module in ((model.spec['risk'],model.danger),
                    (model.spec['payment'],model.loss), (model.spec['rank_input'],model.rank)):
                    if not enabled:
                        for p in module.parameters(): p.add_(100.)
                self.assertTrue(torch.equal(before,model.predict(*self.inp)['logits']))

    def test_optimizer_updates_active_heads_but_never_base_or_disabled_heads(self):
        models = matched_models(234)
        n, a = self.inp[3].shape
        target = dict(labels=torch.tensor([0]),kinds=torch.tensor([0]),rank=torch.tensor([0]),
            risk=torch.ones((n,a,3)),payments=torch.full((n,a,3),.2),
            risk_mask=torch.ones((n,a,3),dtype=torch.bool),loss_mask=torch.ones((n,a,3),dtype=torch.bool))
        for model in models.values():
            before = tensor_hash(model.base.state_dict()); model.train()
            self.assertFalse(model.base.training)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
            out = model.predict(*self.inp); loss,_ = objective(out,target,self.inp,torch.ones(12))
            loss.backward()
            for key, module in (('risk',model.danger),('payment',model.loss),('rank',model.rank)):
                if model.spec[key]: self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
                else: self.assertTrue(all(p.grad is None for p in module.parameters()))
            self.assertTrue(all(p.grad is None for p in model.base.parameters()))
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            opt.step(); self.assertEqual(tensor_hash(model.base.state_dict()), before)

    def test_checkpoint_roundtrip_and_no_private_draw_input(self):
        model = self.models['D']
        a = dataclasses.replace(self.view, public_events=(('tsumo',1,'1m',False,-1,()),))
        b = dataclasses.replace(a, public_events=(('tsumo',1,'9p',False,-1,()),))
        for x,y in zip(sequence(a),sequence(b)): np.testing.assert_array_equal(x,y)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path = Path(folder)/'D.pth'; save(model,path)
            restored = AblationAgent(checkpoint=path).model
            with torch.inference_mode():
                original=model.predict(*self.inp); loaded=restored.predict(*self.inp)
                for name in original:self.assertTrue(torch.equal(original[name],loaded[name]),name)


if __name__ == '__main__': unittest.main()
