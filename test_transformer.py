"""Numerical and contract checks: python -m unittest test_transformer -v."""

from pathlib import Path
import unittest

import torch
from torch.nn import functional as F
from mahjong.shanten import Shanten

from transformer import MahjongTransformer, MultiHeadSelfAttention, mask_illegal_discards
from train_transformer import MahjongMLP, label_hand, make_dataset, multi_optimal_loss


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_attention_matches_reference_and_gradients(self):
        attention = MultiHeadSelfAttention(16, 4).double()
        x = torch.randn(2, 7, 16, dtype=torch.float64, requires_grad=True)
        actual = attention(x)
        q, k, v = attention.qkv(x).reshape(2, 7, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
        expected = attention.output(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2, 7, 16))
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual.square().sum(), (x, *attention.parameters()), retain_graph=True)
        reference_grad = torch.autograd.grad(expected.square().sum(), (x, *attention.parameters()))
        for actual_g, reference_g in zip(actual_grad, reference_grad):
            torch.testing.assert_close(actual_g, reference_g)

    def test_prediction_shapes_mask_and_backward(self):
        model = MahjongTransformer()
        x = torch.zeros(3, 34)
        x[:, :7] = 2
        logits = model(x)
        self.assertEqual(logits.shape, (3, 34))
        torch.testing.assert_close(model(x[0]), logits[0])
        masked = mask_illegal_discards(logits, x)
        self.assertTrue((masked.argmax(-1) < 7).all())
        targets = torch.zeros_like(x, dtype=torch.bool)
        targets[:, :2] = True
        loss = multi_optimal_loss(masked, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_invalid_inputs(self):
        model = MahjongTransformer()
        for bad in [torch.zeros(14), torch.full((34,), .5), torch.full((34,), 5.), torch.full((34,), float('nan'))]:
            with self.assertRaises(ValueError):
                model(bad)
        with self.assertRaises(ValueError):
            mask_illegal_discards(torch.zeros(34), torch.zeros(34))
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(15, 4)

    def test_rule_matches_existing_and_preserves_hand(self):
        # Read definitions only: importing train_multi would train/overwrite weights.
        source = Path(__file__).with_name('train_multi.py').read_text(encoding='utf-8')
        namespace = {}
        exec(source.split('# 5.')[0], namespace)
        data = make_dataset([4, 2, 2], 19)
        self.assertEqual(len(set(map(tuple, data['x'].tolist()))), 8)
        for row, target in zip(data['x'], data['y']):
            hand = row.int().tolist()
            original = hand.copy()
            expected = namespace['best_discards'](hand)
            actual, _ = label_hand(hand, Shanten())
            self.assertEqual(hand, original)
            self.assertEqual([i for i, ok in enumerate(actual) if ok], expected)
            self.assertTrue(torch.equal(torch.tensor(actual), target))

    def test_legacy_mlp_checkpoint_compatible(self):
        model = MahjongMLP()
        model.load_state_dict(torch.load(Path(__file__).with_name('mahjong_model_multi.pth'), weights_only=True))
        self.assertEqual(model(torch.zeros(2, 34)).shape, (2, 34))


if __name__ == '__main__':
    unittest.main()
