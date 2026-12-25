"""Fixed source-pose calibration, applied before both FK preview and robot IK.

Offsets multiply local SMPL-X rotations on the left. They are constant across
all frames and clips, preserving each corrected joint's relative rotations.
Raw model output is never modified in place or overwritten by this module.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .configuration import RuntimePaths

DEFAULT_PROFILE = RuntimePaths.discover().posture_profile
JOINTS = {"spine1": 3, "neck": 12, "head": 15}


def _rotations(poses):
    poses = np.asarray(poses)
    if (
        poses.ndim != 2
        or len(poses) == 0
        or poses.shape[1] < 66
        or poses.shape[1] % 3
        or not np.isfinite(poses).all()
    ):
        raise ValueError("Expected finite SMPL-X axis-angle poses [T,3*J], J >= 22.")
    return Rotation.from_rotvec(poses[:, :66].reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)


def _align(source, target):
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    return Rotation.align_vectors(target[None], source[None])[0].as_matrix()


def _mean_rotation(matrices):
    return Rotation.from_matrix(matrices).mean().as_matrix()


def calibrate_profile(poses, rest, parents):
    """Fit constant offsets from one explicitly chosen neutral-speaking clip.

    Spine1: align the average Spine1-to-neck span with pelvis up.
    Neck: align the average neck-to-head span with pelvis up.
    Head: remove average pitch/roll of the head frame, retaining mean heading.
    """
    from .kinematics import fk

    local = _rotations(poses)
    p, r = fk(local, rest, parents)
    root_inverse = r[:, 0].transpose(0, 2, 1)
    raw_head = root_inverse @ r[:, 15]
    mean_head = _mean_rotation(raw_head)
    forward = mean_head[:, 2]
    heading = np.arctan2(forward[0], forward[2])
    upright_head = Rotation.from_rotvec([0.0, heading, 0.0]).as_matrix()
    up = np.array([0.0, 1.0, 0.0])
    offsets = {}

    span = np.einsum("nij,nj->ni", root_inverse, p[:, 12] - p[:, 3])
    offsets["spine1"] = _align(np.mean(span / np.linalg.norm(span, axis=1)[:, None], axis=0), up)
    adjusted = local.copy()
    adjusted[:, 3] = offsets["spine1"] @ local[:, 3]
    _, r = fk(adjusted, rest, parents)
    parent = _mean_rotation(root_inverse @ r[:, parents[12]])
    neck_mean = _mean_rotation(local[:, 12])
    neck_offset = rest[15] - rest[12]
    offsets["neck"] = _align(neck_mean @ neck_offset, parent.T @ up)
    adjusted[:, 12] = offsets["neck"] @ local[:, 12]
    _, r = fk(adjusted, rest, parents)
    parent = _mean_rotation(root_inverse @ r[:, parents[15]])
    offsets["head"] = parent.T @ upright_head @ _mean_rotation(local[:, 15]).T
    return dict(
        version=1,
        name="upright_greeting_v1",
        method="Constant left-multiplied local rotation offsets; no per-frame or per-clip recentering.",
        coordinateFrame="SMPL-X source axes: pelvis-local Y up. Pelvis rotation and translation are retained.",
        calibrationGoal="Upright mean Spine1-to-neck and neck-to-head spans; level head-frame pitch/roll with original mean heading.",
        offsets=[
            dict(
                name=name,
                joint=JOINTS[name],
                matrix=matrix.tolist(),
                axisAngleDegrees=Rotation.from_matrix(matrix).as_rotvec(degrees=True).tolist(),
            )
            for name, matrix in offsets.items()
        ],
    )


def validate_profile(profile):
    if profile.get("version") != 1:
        raise ValueError("Unsupported posture profile version.")
    entries = profile.get("offsets", [])
    if len(entries) != 3 or {entry.get("joint") for entry in entries} != set(JOINTS.values()):
        raise ValueError("Posture profile must contain Spine1, neck and head offsets.")
    for entry in entries:
        matrix = np.asarray(entry["matrix"], float)
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix), 1, atol=1e-6)
        ):
            raise ValueError("Posture offset must be a proper rotation matrix.")
    return profile


@lru_cache(maxsize=8)
def _read_profile(path):
    raw = Path(path).read_bytes()
    return validate_profile(json.loads(raw)), hashlib.sha256(raw).hexdigest()


class PostureCorrector:
    """Apply one explicit, validated profile while preserving source arrays."""

    def __init__(self, profile_path: str | Path = DEFAULT_PROFILE):
        self.profile_path = Path(profile_path).resolve()

    def correct(self, poses: np.ndarray, enabled: bool = True) -> tuple[np.ndarray, dict]:
        local = _rotations(poses)
        corrected = np.asarray(poses).copy()
        if not enabled:
            return corrected, {"enabled": False}
        profile, sha = _read_profile(str(self.profile_path))
        for entry in profile["offsets"]:
            joint = entry["joint"]
            rotation = np.asarray(entry["matrix"]) @ local[:, joint]
            corrected[:, joint * 3 : joint * 3 + 3] = Rotation.from_matrix(rotation).as_rotvec()
        return corrected, dict(
            enabled=True,
            profile=profile["name"],
            profileSha256=sha,
            method=profile["method"],
            offsets=profile["offsets"],
            calibrationSource=profile.get("calibrationSource"),
        )
