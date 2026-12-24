"""Known-motion checks distinguish velocity accuracy from state consistency."""
import copy
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from robot_motion_prior.normalization import Normalizer
from robot_motion_prior.scripts.kl_experiments import fingerprint, matched_configs
from robot_motion_prior.train import DEFAULT_CONFIG
from robot_motion_prior.velocity_diagnostics import central_velocities, compare_velocities


class VelocityDiagnosticsTests(unittest.TestCase):
    def motion(self):
        t = np.arange(9) / 30
        x = np.zeros((2, 9, 40), dtype=np.float64)
        x[:, :, 9:12] = t[None, :, None] * np.array([.1, -.2, .3])
        # A non-identity initial orientation catches body-vs-base multiplication errors.
        initial = Rotation.from_euler('xyz', [.3, -.5, .6])
        q = (Rotation.from_rotvec(t[:, None] * [0., 0., .7]) * initial).as_quat()
        x[:, :, 12:16] = q
        x[0, ::2, 12:16] *= -1
        x[:, :, 16:19] = [.1, -.2, .3]
        x[:, :, 19:22] = [0, 0, .7]
        for i in range(9):
            x[:, :, 22 + i] = (i + 1) * .01 * t
            x[:, :, 31 + i] = (i + 1) * .01
        return x, t

    def test_linear_and_base_frame_angular_derivatives_and_signs(self):
        x, t = self.motion()
        actual = central_velocities(x, t)
        expected = x[:, 1:-1, np.r_[16:22,31:40]]
        np.testing.assert_allclose(actual, expected, atol=1e-13)
        report = compare_velocities(x, x, t, Normalizer(np.zeros(40), np.ones(40)))
        self.assertLess(report['recorded_stencil_check']['standardized_mse'], 1e-25)

    def test_wrong_output_velocity_is_not_position_error(self):
        actual, t = self.motion(); predicted = actual.copy()
        predicted[:, 1:, 32] += .5
        std = np.ones(40); std[32] = .25
        report = compare_velocities(predicted, actual, t, Normalizer(np.zeros(40), std))
        for name in ('output_vs_recorded', 'output_vs_own_derivative'):
            hand = report[name]['groups']['left_hand']
            self.assertAlmostEqual(hand['standardized_axis_mse_xyz'][1], 4.)
            self.assertAlmostEqual(hand['axis_rmse_original_units_xyz'][1], .5)
        self.assertLess(report['own_derivative_vs_recorded_velocity']['standardized_mse'], 1e-25)

    def test_wrong_positions_with_correct_velocity_are_inconsistent(self):
        actual, t = self.motion(); predicted = actual.copy()
        predicted[:, :, 23] += t * .5
        report = compare_velocities(predicted, actual, t, Normalizer(np.zeros(40), np.ones(40)))
        self.assertEqual(report['output_vs_recorded']['standardized_mse'], 0)
        value = report['output_vs_own_derivative']['groups']['left_hand']['axis_rmse_original_units_xyz'][1]
        self.assertAlmostEqual(value, .5)

    def test_invalid_quaternions_are_counted(self):
        actual, t = self.motion(); predicted = actual.copy(); predicted[:, 2, 12:16] = 0
        report = compare_velocities(predicted, actual, t, Normalizer(np.zeros(40), np.ones(40)))
        group = report['output_vs_own_derivative']['groups']['torso_rotation']
        self.assertEqual(group['invalid_axis_samples_xyz'], [4, 4, 4])

    def test_experiments_change_only_beta_and_preserve_rng(self):
        base = yaml.safe_load(DEFAULT_CONFIG.read_text()); original = copy.deepcopy(base)
        base['model'].update(width=8, gate_width=4)
        configs = matched_configs(base)
        hashes = []
        for cfg in configs:
            before = torch.get_rng_state().clone()
            hashes.append(fingerprint(cfg))
            torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
            compare = copy.deepcopy(cfg); compare['training']['kl_beta'] = .2
            self.assertEqual(compare, base)
        self.assertEqual(len(set(hashes)), 1)
        self.assertEqual([c['training']['kl_beta'] for c in configs], [.2, .05, .01])
        self.assertEqual(original['training']['max_epochs'], configs[0]['training']['max_epochs'])


if __name__ == '__main__':
    unittest.main()
