import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ace_retargeting.direct_ik import fk, human_targets
from emage_face_test.posture_offset import apply_posture_offset, calibrate_profile, validate_profile


def fixture_motion():
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    rest = np.zeros((22, 3))
    rest[3] = [0, 0.12, 0]
    rest[6] = [0, 0.3, 0]
    rest[9] = [0, 0.5, 0]
    rest[12] = [0, 0.66, 0]
    rest[15] = [0.03, 0.83, 0.02]
    rest[13] = [-0.1, 0.55, 0]
    rest[14] = [0.1, 0.55, 0]
    rest[16] = [-0.2, 0.55, 0]
    rest[17] = [0.2, 0.55, 0]
    rest[18] = [-0.4, 0.4, 0]
    rest[19] = [0.4, 0.4, 0]
    rest[20] = [-0.5, 0.2, 0.1]
    rest[21] = [0.5, 0.2, 0.1]
    phase = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    pose = np.zeros((120, 165))
    pose[:, 0] = -0.2
    pose[:, 1] = 0.4 * np.sin(phase)
    pose[:, 9] = 0.3 + 0.04 * np.sin(phase)
    pose[:, 11] = 0.04
    pose[:, 36] = 0.15 + 0.07 * np.sin(phase)
    pose[:, 37] = 0.1 * np.cos(phase)
    pose[:, 38] = 0.15 + 0.03 * np.cos(phase)
    pose[:, 46] = 0.2 + 0.1 * np.sin(phase)
    pose[:, 48] = -0.4 + 0.2 * np.sin(phase)
    return pose, rest, parents


def apply_calibrated(tmp_path):
    poses, rest, parents = fixture_motion()
    profile = calibrate_profile(poses, rest, parents)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    corrected, metadata = apply_posture_offset(poses, profile_path=path)
    return poses, corrected, rest, parents, metadata


def test_fixed_offsets_make_calibration_posture_upright(tmp_path):
    raw, corrected, rest, parents, _ = apply_calibrated(tmp_path)
    local = Rotation.from_rotvec(corrected[:, :66].reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    p, r = fk(local, rest, parents)
    root_inverse = r[:, 0].transpose(0, 2, 1)
    for vector in [p[:, 12] - p[:, 3], p[:, 15] - p[:, 12]]:
        v = np.einsum("nij,nj->ni", root_inverse, vector)
        v /= np.linalg.norm(v, axis=1)[:, None]
        assert np.linalg.norm(v.mean(0) - [0, 1, 0]) < 0.01
    head = root_inverse @ r[:, 15]
    forward = head[:, :, 2]
    up = head[:, :, 1]
    assert abs(forward[:, 1].mean()) < 0.01
    assert abs(up[:, 0].mean()) < 0.01


def test_offsets_preserve_gesture_rotations_and_other_joints(tmp_path):
    original, corrected, _, _, metadata = apply_calibrated(tmp_path)
    selected = [3, 12, 15]
    untouched = [j for j in range(55) if j not in selected]
    np.testing.assert_array_equal(
        original.reshape(-1, 55, 3)[:, untouched], corrected.reshape(-1, 55, 3)[:, untouched]
    )
    assert not np.shares_memory(original, corrected)
    for joint in selected:
        before = Rotation.from_rotvec(original[:, joint * 3 : joint * 3 + 3]).as_matrix()
        after = Rotation.from_rotvec(corrected[:, joint * 3 : joint * 3 + 3]).as_matrix()
        np.testing.assert_allclose(
            before[:-1].transpose(0, 2, 1) @ before[1:],
            after[:-1].transpose(0, 2, 1) @ after[1:],
            atol=1e-12,
        )
    assert metadata["enabled"] and len(metadata["profileSha256"]) == 64


def test_shoulder_relative_arm_targets_are_preserved(tmp_path):
    original, corrected, rest, parents, _ = apply_calibrated(tmp_path)
    a, _, _ = human_targets(original[:, :66], rest, parents, 1)
    b, _, _ = human_targets(corrected[:, :66], rest, parents, 1)
    for name in ["left", "right"]:
        np.testing.assert_allclose(a[name], b[name], atol=1e-12)


def test_disabled_offset_returns_original_without_loading_profile(tmp_path):
    original, _, _ = fixture_motion()
    copy = original.copy()
    result, metadata = apply_posture_offset(
        original, enabled=False, profile_path=tmp_path / "missing.json"
    )
    np.testing.assert_array_equal(original, copy)
    np.testing.assert_array_equal(result, original)
    assert metadata == {"enabled": False}


def test_invalid_profile_and_nonfinite_pose_rejected():
    original, rest, parents = fixture_motion()
    profile = calibrate_profile(original, rest, parents)
    profile["offsets"][0]["matrix"][0][0] = 2
    with pytest.raises(ValueError, match="proper rotation"):
        validate_profile(profile)
    original[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        apply_posture_offset(original, False)
