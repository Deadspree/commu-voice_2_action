import unittest
import numpy as np
import torch
from robot_motion_prior.normalization import Normalizer
from robot_motion_prior.testbench import generate, latent_sequence, choose_latent, metrics, bins


class Toy(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__(); self.inputs=[]; self.fail=fail
    def encoder(self, *args):
        raise AssertionError('Encoder must never be used')
    def prior(self, state, z):
        self.inputs.append(state.clone())
        out=state.clone();out[:,7] += .1*z[:,0]
        if self.fail: out[:]=float('nan')
        return out, None


class TestProbes(unittest.TestCase):
    def setUp(self):
        self.normalizer=Normalizer(np.zeros(40),np.ones(40))
        self.initial=np.zeros(40,np.float32);self.initial[15]=1
    def test_full_prediction_feedback_and_time(self):
        toy=Toy();z=np.ones((600,32),np.float32)
        x,reason=generate(toy,self.normalizer,self.initial,z)
        self.assertEqual(x.shape,(601,40));self.assertEqual(reason,'completed')
        np.testing.assert_array_equal(toy.inputs[1][0].numpy(),x[1])
        self.assertAlmostEqual((len(x)-1)/30,20)
        # Feedback is not projected back to the robot head-yaw limits.
        self.assertGreater(x[-1,7],50)
    def test_early_failure_is_not_sanitized(self):
        x,reason=generate(Toy(True),self.normalizer,self.initial,np.zeros((10,32),np.float32))
        self.assertEqual(len(x),1);self.assertIn('nonfinite',reason)
    def test_reproducible_latent_profiles_and_pairing(self):
        random=latent_sequence('random',100,32,42,1/30)
        smooth=latent_sequence('smooth',100,32,42,1/30)
        constant=latent_sequence('constant',100,32,42,1/30)
        np.testing.assert_array_equal(random,latent_sequence('random',100,32,42,1/30))
        np.testing.assert_array_equal(random[0],smooth[0]);np.testing.assert_array_equal(constant[0],constant[-1])
        self.assertLess(np.mean(np.diff(smooth,axis=0)**2),np.mean(np.diff(random,axis=0)**2))
    def test_goal_search_reduces_target_error_without_future(self):
        initial=self.initial.copy();target=initial.copy();target[7]=.1
        limits=np.tile([-180,180],(9,1));limits[7]=[-10,10]
        z=choose_latent(Toy(),self.normalizer,torch.from_numpy(initial[None]),target,[7],limits,np.random.default_rng(1),np.zeros(32,np.float32),128,1)
        x,_=generate(Toy(),self.normalizer,initial,z[None])
        self.assertLess(abs(x[-1,7]-.1),.1)
    def test_raw_violation_survives_display_clamping(self):
        limits=np.tile([-10,10],(9,1));states=np.tile(self.initial,(3,1));states[1:,0]=np.radians(25)
        ref=dict(joints=[dict(counts=[1]*20)]*9,speedCaps=[45]*9)
        report=metrics(states,1/30,limits,ref)
        self.assertEqual(report['rawLimitFrames'],2)
        self.assertAlmostEqual(report['maxOvershootDegrees'],15,places=4)
        self.assertEqual(report['appliedSpeedViolationTransitions'],1)
        np.testing.assert_array_equal(bins([-10,0,10],-10,10,20),[0,10,19])


if __name__=='__main__':unittest.main()
