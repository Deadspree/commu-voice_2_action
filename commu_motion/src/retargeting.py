"""SMPL-X geometry loading and CommU body retargeting services."""

import json
from typing import Protocol

import numpy as np

from .configuration import RuntimePaths
from .contracts import FloatArray, RetargetedBody
from .fingerprints import sha256_file
from .kinematics import C, GridIK, human_targets, reference


class BodyRetargeter(Protocol):
    @property
    def expected_model_sha256(self) -> str: ...

    def retarget(
        self, poses: FloatArray, betas: FloatArray, arms_only: bool = False
    ) -> RetargetedBody: ...


class SmplxSkeleton:
    """Load and validate the approved body geometry independently of inference."""

    def __init__(self, paths: RuntimePaths):
        self.paths = paths
        self.approved = json.loads(paths.approved_reference.read_text())
        if sha256_file(paths.smplx_model) != self.expected_model_sha256:
            raise ValueError("SMPL-X model differs from the approved reference.")
        with np.load(paths.smplx_model, allow_pickle=False) as model:
            regressor = model["J_regressor"][:22]
            self.neutral = regressor @ model["v_template"]
            self.parents = model["kintree_table"][0, :22].astype(np.int64)
            self.parents[0] = -1
            self.shapes = np.einsum("jv,vck->jck", regressor, model["shapedirs"][:, :, :300])
        if not np.allclose(
            C @ reference(self.neutral) @ C.T,
            self.approved["local_rotation_matrices_canonical"],
            atol=1e-6,
        ):
            raise ValueError("Reference fit changed.")

    @property
    def expected_model_sha256(self) -> str:
        return self.approved["human_model_sha256"]

    def rest_joints(self, betas: FloatArray) -> FloatArray:
        return self.neutral + np.einsum("jck,k->jc", self.shapes[:, :, : len(betas)], betas)


class DirectIkRetargeter:
    """Compose validated human geometry with the existing bounded grid IK solver."""

    def __init__(
        self,
        paths: RuntimePaths,
        skeleton: SmplxSkeleton | None = None,
        solver: GridIK | None = None,
    ):
        self.paths = paths
        self._skeleton = skeleton
        self._solver = solver

    @property
    def skeleton(self) -> SmplxSkeleton:
        if self._skeleton is None:
            self._skeleton = SmplxSkeleton(self.paths)
        return self._skeleton

    @property
    def expected_model_sha256(self) -> str:
        return self.skeleton.expected_model_sha256

    def retarget(
        self, poses: FloatArray, betas: FloatArray, arms_only: bool = False
    ) -> RetargetedBody:
        skeleton = self.skeleton
        targets, human, _ = human_targets(
            poses[:, :66], skeleton.rest_joints(betas), skeleton.parents, 1.0
        )
        if self._solver is None:
            self._solver = GridIK()
        angles, metrics = self._solver.solve(targets, arms_only=arms_only)
        return RetargetedBody(angles, human, skeleton.parents, metrics)
