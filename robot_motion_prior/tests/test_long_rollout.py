"""Verify raw feedback, degree conversion, failure accounting and RNG isolation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from robot_motion_prior.long_rollout import evaluate, log_report, make_loader
from robot_motion_prior.logging import RunLogger
from robot_motion_prior.normalization import Normalizer


class IncrementModel(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.fail = fail
        self.conditions = []
    def forward(self, current, target, sample=True):
        assert sample is False
        self.conditions.append(current.clone())
        prediction = current.clone()
        prediction[:, :9] += .01
        prediction[:, 10] += 1
        if self.fail:
            prediction[(current[:, 39] == 1) & (current[:, 0] > .015)] = float('nan')
        return {'prediction': prediction}


class LongRolloutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.normalizer = Normalizer(np.zeros(40), np.ones(40))
    def loader(self, count=2, fail=False):
        values = torch.zeros(count, 151, 40)
        if fail:
            values[0, :, 39] = 1
        return DataLoader(values, batch_size=count, generator=torch.Generator().manual_seed(42))
    def test_150_steps_use_all_predicted_channels_and_degrees(self):
        model = IncrementModel()
        model.train()
        report = evaluate(model, self.loader(), self.normalizer, [[-1000, 1000]] * 9)
        self.assertTrue(model.training)
        self.assertEqual(len(model.conditions), 150)
        self.assertAlmostEqual(float(model.conditions[149][0, 10]), 149)
        self.assertAlmostEqual(float(model.conditions[149][0, 0]), 1.49, places=5)
        self.assertEqual(report['horizon']['finite_clip_counts'], [2] * 150)
        self.assertEqual(report['scalars']['nonfinite_rollout_count'], 0)
        self.assertAlmostEqual(report['joints']['right_arm_pitch']['at_5s']['mae_deg'], np.degrees(1.5), places=3)
    def test_nonfinite_clips_are_counted_without_correcting_other_clips(self):
        model = IncrementModel(fail=True)
        report = evaluate(model, self.loader(fail=True), self.normalizer, [[-.5, .5]] * 9)
        self.assertEqual(report['failures'], [dict(window=0, first_nonfinite_step=3, seconds=.1)])
        self.assertEqual(report['horizon']['finite_clip_counts'][:4], [2, 2, 1, 1])
        self.assertEqual(report['scalars']['complete_rollout_fraction'], .5)
        self.assertEqual(report['scalars']['nonfinite_rollout_fraction'], .5)
        self.assertEqual(report['scalars']['joint_limit_violation_fraction'], 1)
        self.assertAlmostEqual(report['joints']['head_pitch']['at_5s']['mae_deg'], np.degrees(1.5), places=3)
    def test_diagnostic_loader_does_not_advance_training_rng(self):
        source = SimpleNamespace(normalizer=self.normalizer,
            trajectories=[dict(name='fixture', states=np.zeros((170, 40), np.float32), timestamps=np.arange(170) / 30)])
        state = torch.get_rng_state().clone()
        loader, protocol = make_loader(source, dict(steps=150, windows=8, batch_size=2), 42)
        list(loader)
        torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)
        self.assertEqual(protocol['seconds'], 5)
        self.assertEqual(len(protocol['windows']), 8)
    def test_tensorboard_has_joint_errors_and_failure_counts(self):
        report = evaluate(IncrementModel(fail=True), self.loader(fail=True), self.normalizer, [[-1000, 1000]] * 9)
        with tempfile.TemporaryDirectory() as directory:
            logger = RunLogger(directory)
            log_report(logger, report, 32, 1, figures=True)
            logger.close()
            events = EventAccumulator(str(Path(directory) / 'tensorboard')).Reload()
            tags = events.Tags()['scalars']
            for key in ['nonfinite_rollout_fraction', 'at_5s/mae_deg/right_arm_pitch', 'at_1s/rmse_deg/head_yaw']:
                self.assertIn('validation/rollout_5s/' + key, tags)
            saved = json.loads((Path(directory) / 'rollout_5s/latest.json').read_text())
            self.assertEqual(saved['epoch'], 1)
            self.assertEqual(saved['failures'][0]['first_nonfinite_step'], 3)


if __name__ == '__main__':
    unittest.main()
