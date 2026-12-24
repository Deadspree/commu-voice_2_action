import unittest,json
from pathlib import Path
import numpy as np
import torch
from ace_retargeting.core import endpoint_velocity_loss,endpoint_velocity_errors,generator_loss,ACE
from ace_retargeting.tests.test_core import Prior
from ace_retargeting.fk import UnityFK
from ace_retargeting.geometry_audit import consistency

class VelocityTests(unittest.TestCase):
 def test_channels_direction_and_endpoint_order(self):
  h=torch.zeros(2,97);r=torch.zeros(2,40,requires_grad=True);h[:,88]=3;h[:,89]=4;h[:,92]=-2
  self.assertAlmostEqual(endpoint_velocity_loss(h,r).item(),29**.5,places=5)
  self.assertTrue(torch.allclose(endpoint_velocity_errors(h,r),torch.tensor([[5.,2.,0.]]).expand(2,-1)))
  endpoint_velocity_loss(h,r).backward();self.assertEqual(r.grad[:,:31].abs().sum(),0);self.assertGreater(r.grad[:,31:37].abs().sum(),0)
  r2=torch.zeros(2,40);r2[:,31:40]=h[:,88:97];self.assertEqual(endpoint_velocity_loss(h,r2),0)
 def test_generator_weighting_denormalizes_and_prior_stays_frozen(self):
  torch.manual_seed(4);torch.set_num_threads(2);model=ACE(Prior(),97);h=torch.randn(3,97);p=torch.randn(3,40);mean=torch.randn(40);std=torch.rand(40)+.2
  a,ra,pred=generator_loss(model,h,p,h,mean,std,66,1.,10.,0.)
  b,rb,_=generator_loss(model,h,p,h,mean,std,66,1.,10.,10.)
  self.assertTrue(torch.allclose(b-a,10*endpoint_velocity_loss(h,pred*std+mean),atol=1e-5));b.backward()
  self.assertTrue(all(x.grad is None for x in model.prior.parameters()));self.assertTrue(any(x.grad is not None and x.grad.abs().sum()>0 for x in model.generator.parameters()))
 def test_geometry_detects_redundant_state_disagreement(self):
  cal=json.loads((Path(__file__).parents[1]/'configs/commu_fk.json').read_text());limits=np.radians([[-20,20],[-90,90],[-180,180],[-30,15],[-180,180],[-15,30],[-12,12],[-10,10],[-20,20]])
  fk=UnityFK(cal,limits);x=torch.zeros(5,40);ep,tp=fk(x[:,:9]);x[:,9:12]=tp;x[:,22:31]=ep.reshape(5,9)
  a=consistency(x,fk);self.assertLess(max(a['unclamped']['endpoint_position_mean']),1e-6);self.assertLess(max(a['unclamped']['endpoint_velocity_mean']),1e-6)
  x[:,22]+=.2;x[:,31]+=.3;b=consistency(x,fk)
  self.assertAlmostEqual(b['unclamped']['endpoint_position_mean'][0],.2,places=5);self.assertAlmostEqual(b['unclamped']['endpoint_velocity_mean'][0],.3,places=5)
if __name__=='__main__':unittest.main()
