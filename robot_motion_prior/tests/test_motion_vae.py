"""Protocol tests: injection, conditioning, detach, curriculum and compatibility."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import yaml

from robot_motion_prior.checkpoint import load, data_identity
from robot_motion_prior.dataset import MotionDataset, MotionSequenceDataset
from robot_motion_prior.evaluate import main as evaluate_main
from robot_motion_prior.evaluation import rollout
from robot_motion_prior.export_unity import export
from robot_motion_prior.losses import loss_terms
from robot_motion_prior.models import MotionPrior
from robot_motion_prior.models.mann import MANN
from robot_motion_prior.prepare_dataset import prepare
from robot_motion_prior.sequence_training import (
    curriculum_phase, evaluate_sequences, learning_rate, teacher_probability, train_sequence)
from robot_motion_prior.tests.test_pipeline import write_fixtures
from robot_motion_prior.train import DEFAULT_CONFIG, train


class CurriculumTests(unittest.TestCase):
    def test_paper_schedule_and_lr_endpoints(self):
        def p(epoch, batch=0, offset=0):
            return teacher_probability(epoch, batch, offset, batches=3, steps=8)
        self.assertEqual(p(20,2,7),1)
        self.assertEqual(p(21),1)
        self.assertEqual(p(40,2,7),0)
        self.assertEqual(p(41),0)
        self.assertEqual(p(180),0)
        ramp=[p(epoch,batch,offset) for epoch in range(21,41) for batch in range(3) for offset in range(8)]
        self.assertTrue(all(a>=b for a,b in zip(ramp,ramp[1:])))
        self.assertEqual(curriculum_phase(20,20,20),'teacher')
        self.assertEqual(curriculum_phase(40,20,20),'scheduled')
        self.assertEqual(curriculum_phase(41,20,20),'autoregressive')
        self.assertEqual(learning_rate(0,10),1e-4)
        self.assertEqual(learning_rate(9,10),0)
        self.assertEqual(learning_rate(100,10),0)

    def test_latent_reaches_every_expert_layer(self):
        torch.manual_seed(5)
        model=MANN(width=512)
        previous=torch.randn(2,40)
        z=torch.randn(2,32,requires_grad=True)
        received=[]
        handles=[layer.register_forward_pre_hook(lambda module,args:received.append(args[0].detach().clone())) for layer in model.layers]
        prediction,gates=model(previous,z)
        for handle in handles:handle.remove()
        self.assertEqual([layer.weight.shape for layer in model.layers],[(8,512,72),(8,512,544),(8,40,544)])
        self.assertEqual(model.gate[0].out_features,256)
        self.assertEqual(len(received),3)
        for value in received:torch.testing.assert_close(value[:,:32],z.detach())
        prediction.square().mean().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        torch.testing.assert_close(gates.sum(1),torch.ones(2))

    def test_loss_reductions_are_explicit(self):
        output=dict(prediction=torch.full((2,40),2.),mean=torch.full((2,32),2.),logvar=torch.zeros(2,32))
        total,recon,kl=loss_terms(output,torch.zeros(2,40),.2)
        self.assertAlmostEqual(recon.item(),4)
        self.assertAlmostEqual(kl.item(),2)
        self.assertAlmostEqual(total.item(),4.4,places=5)
        _,recon,kl=loss_terms(output,torch.zeros(2,40),.2,'norm','sum')
        self.assertAlmostEqual(recon.item(),2*np.sqrt(40),places=5)
        self.assertAlmostEqual(kl.item(),64)

    def test_published_default_protocol(self):
        config=yaml.safe_load(DEFAULT_CONFIG.read_text());tc=config['training']
        self.assertEqual((config['model']['width'],config['model']['experts'],config['model']['latent_dim']),(512,8,32))
        self.assertEqual([tc[k] for k in ('teacher_epochs','ramping_epochs','student_epochs')],[20,20,140])
        self.assertEqual(tc['max_epochs'],180);self.assertEqual(tc['rollout_steps'],8)
        self.assertEqual(tc['batch_size'],64);self.assertEqual(tc['kl_beta'],.2)
        self.assertIsNone(tc['patience'])


class FeedbackModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.bias=torch.nn.Parameter(torch.tensor(.2));self.conditions=[];self.targets=[]
    def forward(self,condition,target,sample=True):
        self.conditions.append((condition.detach().clone(),condition.requires_grad,condition.grad_fn))
        self.targets.append(target.detach().clone())
        mu=self.bias*torch.ones(len(condition),32)
        return dict(prediction=condition*.5+self.bias,mean=mu,logvar=mu*0,z=mu,gates=torch.ones(len(condition),8)/8)


class FeedbackTests(unittest.TestCase):
    def run_feedback(self,p):
        torch.manual_seed(42)
        model=FeedbackModel();optimizer=torch.optim.SGD(model.parameters(),lr=0)
        sequence=torch.arange(2*9*40,dtype=torch.float32).view(2,9,40)/100
        with mock.patch.object(optimizer,'step',wraps=optimizer.step) as step:
            updates=list(train_sequence(model,optimizer,sequence,p))
            self.assertEqual(step.call_count,8)
        expected=sequence[:,0]
        for offset,update in enumerate(updates):
            condition,requires_grad,grad_fn=model.conditions[offset]
            torch.testing.assert_close(condition,expected)
            torch.testing.assert_close(model.targets[offset],sequence[:,offset+1])
            self.assertFalse(requires_grad);self.assertIsNone(grad_fn)
            expected=update['output']['prediction'] if update['used_prediction'] else sequence[:,offset+1]
        return updates
    def test_teacher_forcing(self):
        self.assertFalse(any(update['used_prediction'] for update in self.run_feedback(1)))
    def test_autoregressive_encoder_and_decoder_feedback_is_detached(self):
        self.assertTrue(all(update['used_prediction'] for update in self.run_feedback(0)))
    def test_mixed_scheduled_feedback(self):
        updates=self.run_feedback(.5)
        self.assertTrue(any(x['used_prediction'] for x in updates))
        self.assertFalse(all(x['used_prediction'] for x in updates))


class CompatibilityTests(unittest.TestCase):
    def test_windows_versions_evaluation_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);write_fixtures(root/'raw');prepare(root/'raw',root/'prepared')
            dataset=MotionDataset(root/'prepared','train')
            windows=MotionSequenceDataset(dataset,8)
            self.assertEqual(len(windows),8*(24-8))
            for index in range(len(windows)):
                trajectory,start=windows.location(index)
                expected=torch.from_numpy(dataset.normalizer.encode(dataset.trajectories[trajectory]['states'][start:start+9]))
                torch.testing.assert_close(windows[index],expected)
                self.assertEqual(len(windows[index]),9)
            self.assertEqual(windows.location(15),(0,15));self.assertEqual(windows.location(16),(1,0))
            with self.assertRaises(IndexError):windows[len(windows)]
            with self.assertRaisesRegex(ValueError,'No trajectories'):MotionSequenceDataset(dataset,24)
            cfg=yaml.safe_load(DEFAULT_CONFIG.read_text());cfg['cpu_threads']=2
            cfg['model'].update(width=8,gate_width=4)
            cfg['training'].update(batch_size=128,max_epochs=3,teacher_epochs=1,ramping_epochs=1,student_epochs=1,lr_decay_epochs=3,validation_sequence_windows=8)
            run=train(cfg,root/'prepared',root/'run')
            model,normalizer,checkpoint=load(run/'checkpoints/last.pt')
            self.assertEqual(checkpoint['version'],2)
            self.assertTrue(checkpoint['curriculum_complete'])
            self.assertEqual(checkpoint['selection_metric'],'validation/sequence/reconstruction_mse')
            for mode in ('reconstruction','rollout','feedback_rollout'):
                bundle=export(run/'checkpoints/last.pt',root/'prepared',root/mode,mode=mode)
                self.assertEqual(bundle['mode'],mode);self.assertEqual(bundle['checkpointVersion'],2)
            args=['evaluate','--checkpoint',str(run/'checkpoints/last.pt'),'--output',str(root/'eval')]
            with mock.patch('sys.argv',args),mock.patch('builtins.print'):evaluate_main()
            report=json.loads((root/'eval/metrics.json').read_text())
            self.assertEqual(report['checkpoint_version'],2)
            self.assertEqual(report['rollouts'][0]['latent_conditioning'],'recorded')
            self.assertEqual(report['feedback_conditioned_rollouts'][0]['latent_conditioning'],'feedback')
            # Synthesized V1 bundle has the old shapes and omits the architecture version.
            legacy_cfg=dict(cfg,model=dict(width=8,latent_dim=32,experts=8,gate_width=32))
            legacy_model=MotionPrior(**legacy_cfg['model'],decoder_version=1)
            legacy=dict(version=1,config=legacy_cfg,model=legacy_model.state_dict(),normalization=normalizer.to_dict())
            path=root/'legacy.pt';torch.save(legacy,path)
            restored,_,_=load(path)
            previous=torch.randn(3,40);target=torch.randn(3,40)
            torch.testing.assert_close(legacy_model(previous,target,False)['prediction'],restored(previous,target,False)['prediction'],rtol=0,atol=0)
            with self.assertRaisesRegex(ValueError,'cannot resume V2 training'):train(cfg,resume=path)
            self.assertFalse((root/'config.yaml').exists())


if __name__=='__main__':unittest.main()
