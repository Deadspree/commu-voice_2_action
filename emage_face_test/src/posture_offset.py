"""Compatibility API and calibration CLI for fixed source-posture profiles."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from commu_motion.configuration import RuntimePaths
from commu_motion.posture import (
    DEFAULT_PROFILE,
    JOINTS,
    PostureCorrector,
    calibrate_profile,
    validate_profile,
)


def apply_posture_offset(poses, enabled=True, profile_path=DEFAULT_PROFILE):
    return PostureCorrector(profile_path).correct(poses, enabled)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibrate-motion", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new profile path to retain the previous calibration.")
    root = RuntimePaths.discover().project_root
    model = (
        root / "emage_face_test/assets/emage_evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz"
    )
    with np.load(args.calibrate_motion, allow_pickle=False) as data:
        poses = data["poses"]
        betas = data["betas"].reshape(-1)[:300]
    with np.load(model, allow_pickle=False) as data:
        reg = data["J_regressor"][:22]
        rest = reg @ data["v_template"] + np.einsum(
            "jv,vck,k->jc", reg, data["shapedirs"][:, :, : len(betas)], betas
        )
        parents = data["kintree_table"][0, :22].astype(int)
        parents[0] = -1
    profile = calibrate_profile(poses, rest, parents)
    profile["calibrationSource"] = dict(
        file=str(args.calibrate_motion.resolve().relative_to(root))
        if args.calibrate_motion.resolve().is_relative_to(root)
        else str(args.calibrate_motion.resolve()),
        sha256=hashlib.sha256(args.calibrate_motion.read_bytes()).hexdigest(),
        frames=len(poses),
        bodyModelSha256=hashlib.sha256(model.read_bytes()).hexdigest(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()

__all__ = [
    "DEFAULT_PROFILE",
    "JOINTS",
    "PostureCorrector",
    "apply_posture_offset",
    "calibrate_profile",
    "validate_profile",
]
