"""CPU-only direct CommU retargeting using calibrated BEAT2 FK and bounded grid IK.

This experiment bypasses GANs/priors. Source data and trained models are read-only.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from commu_motion.fingerprints import sha256_file as sha

# Compatibility exports for historical experiments and saved scripts.
from commu_motion.kinematics import (
    CLIPS,
    GROUPS,
    HEAD,
    LEFT_TIP,
    LIMITS,
    RIGHT_TIP,
    SPEEDS,
    C,
    GridIK,
    align,
    euler,
    features,
    fk,
    human_targets,
    reference,
)


def export(raw, output, reference_path, speed=0.5, arms_only=False, clip_specs=None):
    raw = Path(raw)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    with np.load(raw / "SMPLX_NEUTRAL_2020.npz", allow_pickle=False) as m:
        reg = m["J_regressor"][:22]
        neutral = reg @ m["v_template"]
        shapes = np.einsum("jv,vck->jck", reg, m["shapedirs"][:, :, :300])
        parents = m["kintree_table"][0, :22].astype(np.int64)
        parents[0] = -1
    approved = json.loads(Path(reference_path).read_text())
    if sha(raw / "SMPLX_NEUTRAL_2020.npz") != approved["human_model_sha256"]:
        raise ValueError("SMPL-X model differs from reference")
    expected = np.array(approved["local_rotation_matrices_canonical"])
    if not np.allclose(C @ reference(neutral) @ C.T, expected, atol=1e-6):
        raise ValueError("Neutral fit differs from approved reference")
    solver = GridIK()
    descriptors = []
    for label, name, start in CLIPS if clip_specs is None else clip_specs:
        path = raw / (name + ".npz")
        with np.load(path, allow_pickle=False) as d:
            if abs(float(d["mocap_frame_rate"]) - 30) > 1e-5:
                raise ValueError("Expected 30Hz")
            poses = d["poses"][start * 30 : start * 30 + 301, :66].copy()
            betas = d["betas"].reshape(-1)[:300]
        if len(poses) != 301:
            raise ValueError("Source clip shorter than ten seconds")
        rest = neutral + np.einsum("jck,k->jc", shapes[:, :, : len(betas)], betas)
        targets, human, ref = human_targets(poses, rest, parents, speed)
        q, metrics = solver.solve(targets, arms_only=arms_only)
        data = dict(
            label=label,
            hz=30,
            humanSpeed=speed,
            armsOnly=arms_only,
            parents=parents.tolist(),
            frames=[
                dict(angles=x.tolist(), human=p.reshape(-1).tolist()) for x, p in zip(q, human)
            ],
        )
        file = label.lower().replace(" ", "_") + ".json"
        (output / file).write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
        np.savez_compressed(
            output / (label.lower() + "_diagnostics.npz"),
            angles=q,
            human=human,
            reference_local_rotation_source=ref,
            **targets,
        )
        descriptors.append(
            dict(
                label=label,
                file=file,
                source=name,
                startSeconds=start,
                sourceSeconds=10,
                playbackSeconds=(len(q) - 1) / 30,
                sourceSha256=sha(path),
                **metrics,
            )
        )
        print(json.dumps(descriptors[-1]), flush=True)
    manifest = dict(
        version=1,
        armsOnly=arms_only,
        activeGroups=["left", "right"] if arms_only else list(GROUPS),
        heldNeutralChannels=[0, 1, 6, 7, 8] if arms_only else [],
        method="Per-part grid inverse kinematics; 1-degree unrestricted lookup and 0.25-degree speed-bounded temporal search",
        hz=30,
        humanSpeed=speed,
        reference=str(reference_path),
        referenceSha256=sha(reference_path),
        modelSha256=sha(raw / "SMPLX_NEUTRAL_2020.npz"),
        localRotationCalibration="R_delta = R_fitted_reference_local.T @ R_BEAT2_local; FK uses R_fitted_reference_local @ R_delta. The fitted pose is the zero reference; recorded XYZ motion is preserved.",
        features=(
            "Part-normalized shoulder-to-wrist XYZ in rotating Spine1 / Body_C axes; torso and head held at zero joint angles"
            if arms_only
            else "Part-normalized shoulder-to-wrist and neck-to-head XYZ in rotating Spine1 / Body_C axes; Spine1 rotation relative pelvis matched to Body_C relative Base_C"
        ),
        firstFrame="Independently initialized from the nearest 1-degree geometric lookup, refined locally; subsequent transitions obey speed limits",
        torsoDistance="Frobenius matrix distance; XYZ error fields for torso contain this matrix distance, not a position distance",
        limitsDegrees=LIMITS.tolist(),
        speedLimitsDegreesPerSecond=SPEEDS.tolist(),
        clips=descriptors,
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--speed", type=float, default=0.5)
    p.add_argument(
        "--arms-only",
        action="store_true",
        help="Search only arm channels; hold torso and head at zero",
    )
    a = p.parse_args()
    if not 0 < a.speed <= 1:
        p.error("--speed must be in (0,1]")
    export(a.raw, a.output, a.reference, a.speed, arms_only=a.arms_only)


if __name__ == "__main__":
    main()

__all__ = [
    "C",
    "CLIPS",
    "GROUPS",
    "HEAD",
    "LEFT_TIP",
    "LIMITS",
    "RIGHT_TIP",
    "SPEEDS",
    "GridIK",
    "align",
    "euler",
    "features",
    "fk",
    "human_targets",
    "reference",
    "sha",
    "export",
]
