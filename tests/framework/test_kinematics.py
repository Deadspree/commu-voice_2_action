"""Asset-free invariants for the production robot geometry and temporal solver."""

import numpy as np

from commu_motion.kinematics import GROUPS, LIMITS, SPEEDS, GridIK, features


def test_reachable_gesture_obeys_limits_and_keeps_tracking_error_small():
    poses = np.zeros((31, 9))
    poses[:, 2] = np.linspace(0, 20, 31)
    poses[:, 4] = np.linspace(0, -15, 31)
    targets = {group: features(poses[:, indices], group) for group, indices in GROUPS.items()}
    result, _ = GridIK().solve(targets)
    assert np.all(result >= LIMITS[:, 0]) and np.all(result <= LIMITS[:, 1])
    assert np.all(np.abs(np.diff(result, axis=0)) * 30 <= SPEEDS + 1e-7)
    for group, indices in GROUPS.items():
        assert (
            np.max(np.linalg.norm(features(result[:, indices], group) - targets[group], axis=-1))
            < 0.008
        )


def test_arms_only_preserves_arm_solution_and_holds_other_body_channels():
    poses = np.zeros((21, 9))
    poses[:, 0] = 8
    poses[:, 6] = 5
    poses[:, 2] = np.linspace(0, 15, 21)
    poses[:, 4] = np.linspace(0, -12, 21)
    targets = {group: features(poses[:, indices], group) for group, indices in GROUPS.items()}
    solver = GridIK()
    full, _ = solver.solve(targets)
    arms, _ = solver.solve(targets, arms_only=True)
    np.testing.assert_array_equal(arms[:, 2:6], full[:, 2:6])
    np.testing.assert_array_equal(arms[:, [0, 1, 6, 7, 8]], 0)
