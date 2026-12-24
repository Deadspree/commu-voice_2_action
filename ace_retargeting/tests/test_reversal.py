import json,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from ace_retargeting.fk import UnityFK,validate
from ace_retargeting.reversal import detect_events,latent_search,measure,joint_oracle
from robot_motion_prior.normalization import Normalizer

class ToyFK(nn.Module):
    def __init__(self):super().__init__();self.register_buffer('positions',torch.zeros(1))
    def forward(self,q):
        e=torch.zeros(*q.shape[:-1],3,3,device=q.device);e[...,0,0]=q[...,0];e[...,1,0]=q[...,1]
        return e,torch.zeros(*q.shape[:-1],3,device=q.device)
class ToyPrior(nn.Module):
    def forward(self,p,z):
        q=p.clone();q[:,0]=p[:,0]+.005*z[:,0];q[:,22]=q[:,0];return q,None

class ReversalTests(unittest.TestCase):
    def test_fk_matches_unity_and_gradient_matches_finite_difference(self):
        c=json.loads((Path(__file__).parents[1]/'configs/commu_fk.json').read_text())
        limits=np.radians(np.array([[-20,20],[-90,90],[-180,180],[-30,15],[-180,180],[-15,30],[-12,12],[-10,10],[-20,20]],np.float32))
        report=validate(c,limits);self.assertLess(report['max_endpoint_error'],1e-5)
        fk=UnityFK(c,limits).double();q=torch.tensor(np.array([np.radians(c['samples'][1]['angles'][:9])]),dtype=torch.float64,requires_grad=True)
        value=fk(q)[0][0,0].sum();value.backward();grad=float(q.grad[0,4]);eps=1e-5
        with torch.no_grad():
            a=q.clone();b=q.clone();a[0,4]+=eps;b[0,4]-=eps
            fd=float((fk(a)[0][0,0].sum()-fk(b)[0][0,0].sum())/(2*eps))
        self.assertAlmostEqual(grad,fd,places=6)
    def test_events_are_human_reversals_with_aligned_valid_initial_motion(self):
        t=np.arange(301);h=np.zeros((301,97),np.float32);x=.2*np.sin(t*2*np.pi/60);y=.2*np.sin((t+15)*2*np.pi/60)
        h[:,79]=x;h[:,82]=y;states=np.zeros((301,40),np.float32);states[:,0]=x;states[:,1]=y
        events=detect_events(h,states,ToyFK(),np.tile([-1,1],(9,1)),np.ones(9),np.ones(9)*3.5)
        self.assertEqual(len(events),2)
        for e in events:self.assertTrue(e['initiallyAligned']);self.assertGreater(e['turnDegrees'],100)
    def test_latent_search_can_follow_a_reversal_without_changing_prior(self):
        torch.set_num_threads(2);n=Normalizer(np.zeros(40),np.ones(40));initial=np.zeros(40,np.float32)
        target=np.zeros((9,3),np.float32);target[:,0]=[0,.02,.04,.06,.04,.02,0,-.02,-.04]
        limits=torch.tensor([[-1.,1.]]*9);caps=torch.ones(9);fk=ToyFK();prior=ToyPrior()
        result=latent_search(SimpleNamespace(prior=prior),n,fk,initial,target,0,np.zeros((8,32),np.float32),caps,limits,iterations=60,restarts=3)
        error=measure(result['states'],target,fk,limits.numpy(),caps.numpy(),0)
        baseline=np.tile(initial,(9,1));zero=measure(baseline,target,fk,limits.numpy(),caps.numpy(),0)
        self.assertTrue(result['feasible']);self.assertLess(error['handPositionError'],zero['handPositionError']*.7)
        self.assertEqual(error['rawLimitFrames'],0);self.assertEqual(error['speedViolationTransitions'],0)
    def test_acceleration_audit_rejects_a_speed_valid_abrupt_turn(self):
        states=np.zeros((5,40),np.float32);states[:,0]=[0,.015,0,.015,0]
        report=measure(states,np.zeros((5,3),np.float32),ToyFK(),np.tile([-1,1],(9,1)),np.ones(9),0,initial_velocity=np.zeros(9),acc_caps=np.ones(9)*3.5)
        self.assertEqual(report['speedViolationTransitions'],0)
        self.assertGreater(report['accelerationViolationTransitions'],0)
    def test_joint_reference_respects_speed_and_acceleration(self):
        torch.set_num_threads(2);initial=np.zeros(40,np.float32);target=np.zeros((13,3),np.float32);target[:,0]=[0,.01,.02,.03,.04,.03,.02,.01,0,-.01,-.02,-.03,-.04]
        limits=torch.tensor([[-1.,1.]]*9);caps=torch.ones(9);acc=torch.ones(9)*3.5
        result=joint_oracle(ToyFK(),initial,target,0,caps,limits,iterations=60,initial_velocity=torch.zeros(9),acc_caps=acc)
        states=np.tile(initial,(13,1));states[:,:9]=result['angles']
        report=measure(states,target,ToyFK(),limits.numpy(),caps.numpy(),0,False,np.zeros(9),acc.numpy())
        self.assertTrue(result['feasible']);self.assertEqual(report['rawLimitFrames'],0);self.assertEqual(report['speedViolationTransitions'],0);self.assertEqual(report['accelerationViolationTransitions'],0)

if __name__=='__main__':unittest.main()
