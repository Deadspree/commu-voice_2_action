import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from ace_retargeting.prepare import hierarchy,fk

class FrameTests(unittest.TestCase):
    def test_global_transform_invariance_and_rotating_torso(self):
        rng=np.random.default_rng(5);n=10;rest=rng.normal(size=(22,3));parents=np.r_[0,np.arange(21)]
        poses=rng.normal(0,.1,(n,165));p,r=fk(poses,rest,parents,np.zeros((n,3)))
        x=hierarchy(p,r,2.)
        g=Rotation.from_euler('xyz',[.3,.7,-.2]).as_matrix();shift=np.array([2,7,-4])
        transformed=hierarchy(p@g.T+shift,g@r,2.)
        np.testing.assert_allclose(x,transformed,atol=1e-5)
        self.assertEqual(x.shape,(10,97));np.testing.assert_allclose(x[:,:3],0,atol=1e-6)
    def test_rigid_rotation_preserves_all_local_coordinates(self):
        rng=np.random.default_rng(8);rest=rng.normal(size=(22,3));parents=np.r_[0,np.arange(21)]
        poses=np.zeros((20,165));poses[:,0]=np.linspace(0,1,20)
        p,r=fk(poses,rest,parents,np.zeros((20,3)));x=hierarchy(p,r,2)
        np.testing.assert_allclose(x[:,66:69],np.tile(x[0,66:69],(20,1)),atol=1e-6)
        np.testing.assert_allclose(x[:,88:97],0,atol=1e-6)
    def test_chest_rotation_changes_torso_orientation_not_pelvis(self):
        rest=np.zeros((22,3));rest[:,1]=np.arange(22)*.1;parents=np.zeros(22,int);parents[20]=9;parents[21]=9;parents[15]=9
        poses=np.zeros((10,165));poses[:,27]=np.linspace(0,.5,10)
        p,r=fk(poses,rest,parents,np.zeros((10,3)));x=hierarchy(p,r,2)
        self.assertGreater(np.linalg.norm(x[-1,69:73]-x[0,69:73]),.1)
        np.testing.assert_allclose(x[:,88:97],0,atol=1e-5)

if __name__=='__main__':unittest.main()
