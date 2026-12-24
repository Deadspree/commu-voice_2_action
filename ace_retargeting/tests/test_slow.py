import unittest
import numpy as np
from ace_retargeting.slow_comparison import stretch_pose
from ace_retargeting.prepare import fk,hierarchy

class SlowTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(1);self.rest=rng.normal(size=(22,3));self.parents=np.r_[0,np.arange(21)]
        self.pose=np.zeros((31,165));self.pose[:,27]=np.linspace(0,.3,31)
        self.trans=np.zeros((31,3));self.trans[:,0]=np.linspace(0,2,31)
    def test_time_stretch_keeps_poses_and_recomputes_velocities(self):
        original,_=stretch_pose(self.pose,self.trans,1,self.rest,self.parents)
        half,info=stretch_pose(self.pose,self.trans,.5,self.rest,self.parents)
        self.assertEqual(info['outputFrames'],61);self.assertEqual(info['outputSeconds'],2)
        np.testing.assert_allclose(half[::2,:73],original[:,:73],atol=1e-5)
        np.testing.assert_allclose(half[2:-2:2,76:79],original[1:-1,76:79]*.5,atol=1e-5)
        for x in [original,half]:
            np.testing.assert_allclose(x[:,:3],0,atol=1e-6)
            np.testing.assert_allclose(x[:,27:30],x[:,66:69],atol=1e-6)
        self.assertTrue(np.isfinite(half).all())
    def test_quarter_speed_does_not_repeat_frames(self):
        slow,info=stretch_pose(self.pose,self.trans,.25,self.rest,self.parents)
        self.assertEqual(info['outputFrames'],121);self.assertEqual(info['outputSeconds'],4)
        self.assertGreater(np.linalg.norm(slow[1,69:73]-slow[0,69:73]),0)
        np.testing.assert_allclose(np.linalg.norm(slow[:,69:73],axis=1),1,atol=1e-6)
    def test_invalid_speed_rejected(self):
        for speed in [0,-1,2]:
            with self.assertRaises(ValueError):stretch_pose(self.pose,self.trans,speed,self.rest,self.parents)

if __name__=='__main__':unittest.main()
