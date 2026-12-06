import unittest
import torch
from train_e1b import objective, offset, metrics, combined_logits, heads, risk_head


class TestE1B(unittest.TestCase):
    def test_ranking_and_padding(self):
        y = torch.tensor([[1.,0.,-1.]])
        z = torch.tensor([[2.,-2.,99.]])
        w = torch.tensor(3.)
        self.assertLess(objective(z,y,w), objective(-z,y,w))
        self.assertTrue(torch.allclose(objective(z,y,w),objective(z[:,:2],y[:,:2],w)))
        m = metrics(z.sigmoid(),y,torch.tensor([[True,False,False]]))
        self.assertEqual(m['all']['accuracy'],1.)
        self.assertIsNone(m['unchosen']['accuracy'])

    def test_no_mixed_pairs(self):
        y = torch.zeros(1,3)
        self.assertAlmostEqual(float(objective(y,y,torch.tensor(2.))),0.69314718,places=6)
        with self.assertRaises(ValueError):
            offset(y,y)
        with self.assertRaises(ValueError):
            objective(y,y-1,torch.tensor(1.))

    def test_calibration(self):
        z = torch.tensor([2.,3.,4.,5.])
        b = offset(z,torch.tensor([0.,0.,0.,1.]))
        self.assertAlmostEqual(float((z+b).sigmoid().mean()),.25,places=6)

    def test_only_discard_safety_changes(self):
        old, risk = heads(2),risk_head(2)
        x = torch.randn(1,3,8)
        mask = torch.tensor([[True,False,True]])
        actual = combined_logits(old,risk,.5,x,mask)
        self.assertTrue(torch.equal(actual[..., [0,2]],old(x)[..., [0,2]]))
        self.assertTrue(torch.equal(actual[~mask],old(x)[~mask]))
        self.assertTrue(torch.allclose(actual[...,1][mask],-risk(x).squeeze(-1)[mask]-.5))
        with self.assertRaises(ValueError):
            combined_logits(old,risk,0.,x,mask.float())
