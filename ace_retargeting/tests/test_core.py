import unittest
import torch
from torch import nn
from ace_retargeting.core import ACE,discriminator_loss,generator_loss,feature_loss

class Prior(nn.Module):
    def __init__(self):super().__init__();self.layer=nn.Linear(72,40)
    def forward(self,p,z):return self.layer(torch.cat([p,z],-1)),None

class CoreTests(unittest.TestCase):
    def test_freeze_parameters_but_keep_generator_gradient(self):
        torch.manual_seed(9);torch.set_num_threads(2)
        model=ACE(Prior(),97)
        h=torch.randn(4,97);p=torch.randn(4,40)
        loss,_,_=generator_loss(model,h,p,h,torch.zeros(40),torch.ones(40),66)
        loss.backward()
        self.assertTrue(all(x.grad is None for x in model.prior.parameters()))
        self.assertTrue(any(x.grad is not None and x.grad.abs().sum()>0 for x in model.generator.parameters()))
    def test_discriminator_detaches_generated_transitions(self):
        model=ACE(Prior(),97);p=torch.randn(4,40);fake=torch.randn(4,40,requires_grad=True)
        loss,report=discriminator_loss(model,p,p,p,fake)
        loss.backward();self.assertIsNone(fake.grad)
        self.assertTrue(torch.isfinite(loss));self.assertGreaterEqual(report['gradient_penalty'],0)
    def test_feature_layout_and_quaternion_sign(self):
        r=torch.randn(5,40);h=torch.zeros(5,97);h[:,66:]=r[:,9:];h[:,69:73]*=-1
        self.assertLess(feature_loss(h,r,66),1e-6)

if __name__=='__main__':unittest.main()
