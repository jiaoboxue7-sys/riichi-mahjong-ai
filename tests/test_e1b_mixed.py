import unittest
import torch
from e1b_policy import MixedPredictors
from e_policy import heads
from train_e1b import risk_head,combined_logits

class MixedSafety(unittest.TestCase):
    def test_mixed_and_discard_only(self):
        torch.manual_seed(7)
        a=heads(2);b=risk_head(2)
        p=MixedPredictors(2,a.state_dict(),b.state_dict(),.3).eval()
        x=torch.randn(2,3,8)
        actions=torch.zeros(2,3,86)
        actions[0,0,0]=1
        actions[0,1,4]=1
        actions[1,:,0]=1
        mask=torch.tensor([[True,True,False],[True,True,True]])
        got=p(x,actions,mask)
        expected=combined_logits(a,b,.3,x,actions[...,0].bool()&mask).sigmoid()
        self.assertTrue(torch.equal(got[0,:,1],torch.zeros(3)))
        self.assertTrue(torch.allclose(got[1],expected[1]))
        self.assertTrue(torch.allclose(got[0,:,0],expected[0,:,0]))
        self.assertTrue(torch.allclose(got[0,:,2],expected[0,:,2]))

if __name__=='__main__':unittest.main()
