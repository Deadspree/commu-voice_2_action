import unittest
from pathlib import Path
import tempfile,hashlib
import numpy as np
import torch
from robot_motion_prior.normalization import Normalizer
from ace_retargeting.compare import matched,select_windows

class Generator:
    def __init__(self,delta,fail=False):self.delta=delta;self.fail=fail;self.inputs=[]
    def generate(self,h,p):
        self.inputs.append(p.clone());x=p.clone();x[:,0]+=self.delta
        if self.fail and len(self.inputs)==3:x[:]=float('nan')
        return x,None

class CompareTests(unittest.TestCase):
    def test_synchronization_identical_seed_and_raw_feedback(self):
        a=Generator(.1);b=Generator(-.2);n=Normalizer(np.zeros(40),np.ones(40))
        h=np.zeros((301,97),np.float32);initial=np.zeros(40,np.float32)
        frames,reason=matched(a,b,n,h,initial,np.zeros(97,np.float32),np.ones(97,np.float32))
        self.assertEqual(len(frames),301);self.assertEqual(frames[-1]['timestamp'],10)
        self.assertEqual(frames[0]['bestState'],frames[0]['lastState']);self.assertEqual(reason,'completed')
        np.testing.assert_allclose(a.inputs[1][0].numpy(),frames[1]['bestState'])
        self.assertGreater(frames[-1]['bestState'][0],20) # no robot-limit clamp in feedback
    def test_failure_stops_both_on_shared_finite_prefix(self):
        n=Normalizer(np.zeros(40),np.ones(40));h=np.zeros((20,97),np.float32)
        frames,reason=matched(Generator(.1),Generator(.2,True),n,h,np.zeros(40,np.float32),np.zeros(97,np.float32),np.ones(97,np.float32))
        self.assertEqual(len(frames),3);self.assertIn('last',reason)
    def test_selection_uses_test_human_motion_only(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);names=[];hashes={}
            for i in range(5):
                x=np.zeros((601,97),np.float32);x[:,88:97]=i
                name=f'{i}.npz';np.savez(root/name,states=x);names.append(name);hashes[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
            selected=select_windows(root,dict(splits={'test':names},prepared_sha256=hashes),10)
            self.assertEqual([x['label'] for x in selected],['Quiet','Typical','Active'])
            self.assertEqual(sorted(x['energy'] for x in selected),[x['energy'] for x in selected])

if __name__=='__main__':unittest.main()
