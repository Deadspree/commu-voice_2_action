"""Analytic frame invariants plus a complete prepare/train/resume/export smoke test."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import shutil
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from robot_motion_prior.state import JOINTS,MARKERS,SCHEMA,build_states,angular_velocity
from robot_motion_prior.prepare_dataset import prepare
from robot_motion_prior.dataset import MotionDataset, MotionSequenceDataset
from robot_motion_prior.normalization import Normalizer
from robot_motion_prior.models import MotionPrior
from robot_motion_prior.models.mann import BlendedLinear
from robot_motion_prior.losses import loss_terms
from robot_motion_prior.train import train,DEFAULT_CONFIG
from robot_motion_prior.export_unity import export

LIMITS=[[-20,20],[-90,90],[-180,180],[-30,15],[-180,180],[-15,30],[-12,12],[-10,10],[-20,20]]

def raw_fixture(index=0,global_rotation=None,global_position=None,torso_only=False):
    n=24;t=np.arange(n)/30;phase=index*.4+t
    angles=np.column_stack([np.sin(phase+i)*min(abs(a),abs(b))*.4 for i,(a,b) in enumerate(LIMITS)])
    br=Rotation.from_euler('xyz',[.2,.7,-.1]) if global_rotation is None else global_rotation
    bp=np.array([3.,-2.,5.]) if global_position is None else np.asarray(global_position)
    relr=Rotation.from_euler('xy',angles[:,:2],degrees=True)
    wr=br*relr
    relp=relr.apply(np.tile([0.,2.5,0.],(n,1)))+[0,3.,0]
    wp=br.apply(relp)+bp
    raw={'trajectory_id':np.full(n,index),'frame':np.arange(n),'timestamp':t}
    def add(prefix,v):
        for j in range(v.shape[1]):raw[f'{prefix}_{j}']=v[:,j]
    add('q',angles);add('torso_world_position',wp);add('torso_world_orientation',wr.as_quat())
    add('torso_base_position',relp);add('torso_base_orientation',relr.as_quat())
    for i,name in enumerate(('left_hand','right_hand','head')):
        local=np.tile([i-1.,i*.6+1.,.3],(n,1))
        if not torso_only:local[:,2]+=.1*np.sin(phase*(i+1))
        add(name+'_world',wr.apply(local)+wp);add(name+'_local',local)
    meta=dict(schema_version=1,complete=True,frames=n,trajectory_id=index,joint_names=list(JOINTS),fixed_timestep=1/30,
              joint_limits_degrees=[dict(name=name,min=a,max=b) for name,(a,b) in zip(JOINTS,LIMITS)],reference_length=10.,
              base_world_position=bp.tolist(),base_world_orientation_xyzw=br.as_quat().tolist(),controller_mapping=SCHEMA['controller_mapping'],
              markers=[dict(name=name,parent=parent,local_position=position,local_orientation_xyzw=[0,0,0,1]) for name,parent,position in MARKERS])
    return raw,meta

def write_fixtures(root):
    root.mkdir()
    for i in range(10):
        raw,meta=raw_fixture(i);path=root/f'trajectory_{i:05d}.csv'
        with path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(raw);w.writerows(zip(*raw.values()))
        path.with_suffix('.json').write_text(json.dumps(meta))

class FrameTests(unittest.TestCase):
    def test_global_rigid_transform_invariance(self):
        a,ma=raw_fixture();b,mb=raw_fixture(global_rotation=Rotation.from_euler('zyx',[1.,-.3,.8]),global_position=[-5,20,7])
        x,_=build_states(a,ma);y,_=build_states(b,mb);np.testing.assert_allclose(x,y,atol=1e-6)
    def test_rotating_torso_frame_and_derivative(self):
        a,meta=raw_fixture(torso_only=True);x,_=build_states(a,meta)
        np.testing.assert_allclose(x[:,22:31],np.broadcast_to(x[0,22:31],(len(x),9)),atol=1e-6)
        self.assertGreater(np.linalg.norm(x[:,19:22]),.01);np.testing.assert_allclose(x[:,31:],0,atol=1e-6)
        b,mb=raw_fixture();y,_=build_states(b,mb);self.assertGreater(np.linalg.norm(y[:,31:]),.01)
    def test_quaternion_sign_and_validation(self):
        a,m=raw_fixture();x,t=build_states(a,m)
        for prefix in ('torso_world_orientation','torso_base_orientation'):
            for i in range(4):a[f'{prefix}_{i}'][::2]*=-1
        y,_=build_states(a,m);np.testing.assert_allclose(x,y,atol=1e-6)
        a['left_hand_local_0'][0]+=1
        with self.assertRaisesRegex(ValueError,'endpoint frames'):build_states(a,m)
        q=Rotation.from_rotvec(np.column_stack([np.zeros(20),np.zeros(20),np.arange(20)*.01])).as_quat();q[::2]*=-1
        np.testing.assert_allclose(angular_velocity(q,np.arange(20)*.1),np.tile([0,0,.1],(20,1)),atol=1e-8)
    def test_limits_and_fixed_sampling(self):
        a,m=raw_fixture();a['q_0'][0]=100
        with self.assertRaisesRegex(ValueError,'limit'):build_states(a,m)
        a,m=raw_fixture();a['timestamp'][2]+=.001
        with self.assertRaisesRegex(ValueError,'Nonuniform'):build_states(a,m)

class ModelTests(unittest.TestCase):
    def test_layer_parameter_blending_and_gradients(self):
        torch.manual_seed(7);layer=BlendedLinear(5,3,4);x=torch.randn(6,5,requires_grad=True);g=torch.randn(6,4).softmax(-1)
        expected=torch.einsum('boi,bi->bo',torch.einsum('be,eoi->boi',g,layer.weight),x)+g@layer.bias
        actual=layer(x,g);torch.testing.assert_close(actual,expected)
        actual.sum().backward();self.assertTrue(torch.isfinite(x.grad).all())
    def test_default_architecture_and_full_state_loss(self):
        torch.set_num_threads(2);model=MotionPrior();a=torch.randn(3,40);b=torch.randn(3,40);o=model(a,b)
        self.assertEqual(o['prediction'].shape,(3,40));self.assertEqual(o['mean'].shape,(3,32));self.assertEqual(o['gates'].shape,(3,8))
        total,recon,kl=loss_terms(o,b,1e-4);torch.testing.assert_close(recon,(o['prediction']-b).square().mean())
        total.backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

class IntegrationTests(unittest.TestCase):
    def test_duplicate_sessions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);write_fixtures(root/'raw')
            for suffix in ('.csv','.json'):shutil.copyfile(root/'raw'/('trajectory_00000'+suffix),root/'raw'/('trajectory_duplicate'+suffix))
            with self.assertRaisesRegex(ValueError,'Duplicate motion'):prepare(root/'raw',root/'out')

    def test_prepare_resume_tensorboard_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw=root/'raw';processed=root/'prepared';write_fixtures(raw);manifest=prepare(raw,processed)
            splits=[set(v) for v in manifest['splits'].values()];self.assertFalse(splits[0]&splits[1] or splits[0]&splits[2] or splits[1]&splits[2])
            data=MotionDataset(processed,'train');self.assertEqual(len(data),sum(len(t['states'])-1 for t in data.trajectories))
            fitted=Normalizer.fit([t['states'] for t in data.trajectories]);np.testing.assert_array_equal(fitted.mean,data.normalizer.mean)
            np.testing.assert_allclose(data.normalizer.decode(data.normalizer.encode(data.trajectories[0]['states'])),data.trajectories[0]['states'],atol=1e-6)
            cfg=yaml.safe_load(DEFAULT_CONFIG.read_text());cfg['cpu_threads']=2;cfg['model']['width']=8;cfg['model']['gate_width']=4
            cfg['training'].update(batch_size=128,max_epochs=4,log_steps=1,diagnostics_epochs=10,teacher_epochs=1,ramping_epochs=1,student_epochs=2,lr_decay_epochs=4,validation_sequence_windows=8)
            whole=train(cfg,processed,root/'whole');part=train(cfg,processed,root/'resumed',epochs=2)
            resumed=train(cfg,processed,resume=part/'checkpoints/last.pt',epochs=4)
            a=torch.load(whole/'checkpoints/last.pt',weights_only=False);b=torch.load(resumed/'checkpoints/last.pt',weights_only=False)
            self.assertEqual(a['global_step'],b['global_step']);self.assertEqual(b['epoch'],4);self.assertTrue(b['curriculum_complete']);self.assertEqual(b['phase'],'autoregressive')
            for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
            ea=EventAccumulator(str(resumed/'tensorboard')).Reload();tags=ea.Tags()
            for name in ('validation/reconstruction_norm','validation/persistence_reconstruction_norm','train/step/gradient_norm','validation/angle_mae_deg/mean','validation/sequence/reconstruction_mse','train/step/teacher_probability','schedule/prediction_feedback_fraction'):
                self.assertIn(name,tags['scalars']);events=ea.Scalars(name);self.assertTrue(all(np.isfinite(e.value) for e in events));self.assertEqual([e.step for e in events],sorted(set(e.step for e in events)))
            self.assertIn('diagnostics/latent_mean',tags['histograms']);self.assertIn('trajectories/joint_angles',tags['images'])
            bundle=export(resumed/'checkpoints/best.pt',processed,root/'playback');self.assertEqual(len(bundle['schemaHash']),64)
            self.assertEqual(len(bundle['frames'][0]['predictedState']),40);self.assertEqual(bundle['frames'][0]['predictedAngles'][9:],[0]*5)
            damaged=processed/manifest['splits']['train'][0];damaged.write_bytes(damaged.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):MotionDataset(processed,'train')

if __name__=='__main__':unittest.main()
