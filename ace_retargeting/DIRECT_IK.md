# Direct CommU retargeting pilot (Mac CPU)

This independent baseline bypasses the GAN and motion prior. It searches the existing
Unity controller's allowed joint angles, using FK to score each candidate. It does
not send commands to a physical robot or change training data/checkpoints.

## Open in Unity

Use the **top menu** `CommU > Direct IK > Open Comparison`, then press Play.
The left column is the human; the right is CommU. Front views are above side views.
Click **Choose motion** to select a clip. **Previous/Next** browse the choices;
**Pause**, **Restart**, and the timeline slider control playback.
There is one human and one robot, seen through four cameras.

The source is ten seconds from each existing BEAT2 validation example, stretched to
20 seconds (0.5×) using local-rotation SLERP, sampled at 30 Hz. All search and FK
runs on the Mac CPU. Only the raw files and SMPL-X model were copied from the lab.

## Reference pose and correspondence

The approved fitted neutral pose is stored in
`outputs/ace_retargeting/reference_pose_commu_20261207/neutral_pose_fit.json`.
The same bone-length-preserving fit is computed for each source subject's shape.
It becomes the zero reference for the new skeleton. BEAT2 is rebased as:

```
R_delta_local = R_reference_local.T @ R_BEAT2_local
R_posed_local = R_reference_local @ R_delta_local
```

Thus delta=identity gives the approved arms-down default, while recorded BEAT2
motion retains its original XYZ trajectories. Applying the fitted rotations
DIRECTLY on top of the recorded rotations would distort the source gestures.
A reference-pose change by itself does not change an XYZ retargeting objective.

Mappings use actual control pivots, not the older motion-prior chest/base markers:

| Human | Robot |
| --- | --- |
| pelvis 0 | Base_C pivot |
| Spine1 3 | Body_C pivot |
| neck 12 | Face_C pivot |
| left/right shoulder 16/17 | Arm_L_C / Arm_R_C |
| left/right wrist 20/21 | left/right hand-tip EE |
| head 15 | defined central head marker |

Named left matches named left. No facial joints are used. The full pelvis
rotation is removed, with no ground reference. Wrist/head vectors use the
rotating Spine1 axes; robot vectors use rotating Body_C axes. Each wrist position
is relative to its shoulder, divided by that subject's fixed upper-arm+forearm
length. Robot tips use the fixed shoulder-to-tip radius. Neck-to-head vectors
use their fixed neutral neck-to-head length on each skeleton.

Torso orientation relative pelvis is matched to Body_C orientation relative
Base_C. Their pivot-position offsets are fixed and cannot drive torso rotation.
The controller labels `body_yaw` and `body_pitch` actually drive local X and Y
respectively; this experiment preserves that existing mapping.

## Search and limits

* Solve torso (2 angles), each arm (2), and head (3) separately. This is possible
  because endpoint vectors are expressed in torso axes.
* Build a 1-degree global FK lookup per group, using a KD-tree to find the closest
  candidates. This also estimates geometric error without temporal speed limits.
* Initialize the first frame from that lookup and refine locally. There is no
  neutral-to-first-frame transition in the clip.
* For every later frame, search a 0.25-degree grid around the previous pose,
  bounded by joint limits and per-frame speed limits. Include the previous pose
  and exact search boundaries. Score squared part-normalized XYZ error; torso
  uses squared Frobenius distance between rotation matrices.
* Add a very small change penalty (1e-7 times normalized angle-change squared)
  to break near-ties, particularly for the underdetermined 3-angle head point.

Limits match `CS_JointLimitDefinition`: body X [-20,20], body Y [-90,90],
right arm pitch [-180,180], roll [-30,15], left pitch [-180,180], roll [-15,30],
head pitch [-12,12], yaw [-10,10], roll [-20,20] degrees. Speed caps are body
45, arms 90, head 30 degrees/second, per channel. No acceleration/jerk limit or
collision checking is added. No joint-angle wraparound bypasses physical limits.

This is bounded numerical IK using grid search, not a learned model and not
an exhaustive Cartesian search over all nine angles. Grid resolution means the
unrestricted result is approximate, not a certified global optimum.

A bent human elbow puts the wrist inside its maximum shoulder-to-wrist radius;
CommU's rigid arm tip has a constant radius. Therefore identical normalized XYZ
may be impossible even with a good direction match. The head point alone also
cannot specify a unique head orientation or reliably capture nodding around a
nearby head pivot. The output reports these residuals rather than relaxing limits.

## Reproduce

From the repository root, with conda environment `commu-voice-2-action`:

```sh
python -m ace_retargeting.direct_ik \
  --raw dataset/direct_ik_source \
  --reference outputs/ace_retargeting/reference_pose_commu_20261207/neutral_pose_fit.json \
  --output outputs/ace_retargeting/direct_ik_new_run
```

The output must be a fresh folder. Change the preview component's Data Folder to
that path to view another run. The default player reads
`outputs/ace_retargeting/direct_ik_20261207`.

Each clip JSON contains joint angles in degrees and the human's 22 displayed
joint positions. Diagnostic NPZ files contain target vectors, angles, human
positions and fitted local reference matrices. `manifest.json` records source
hashes, calibration convention, limits, mean/p95 normalized XYZ errors,
approximate unrestricted errors, direction errors and actual peak speeds.
Torso error fields contain matrix distance rather than XYZ distance.

Validation includes the approved neutral fit, preserved bone lengths, known
reachable motions, impossible targets, all output limits and transition speed
bounds. An independent batch run of the actual Unity controller checks FK at
five frames in all three clips; see `unity_fk_validation.json` in the output.

## Separate arms-only comparison

The original **Open Comparison** entry and its output folder remain available.
Use **CommU > Direct IK > Open Arms Only Comparison**, then Play, for the added
version. It saves a separate `DirectIkArmsOnlyComparison.unity` scene and reads
`outputs/ace_retargeting/direct_ik_arms_only_20261207`.

Only the four arm channels are searched. Robot torso and head channels are held
at zero (the controller's neutral pose) throughout every clip; head/neck target
markers on the robot are hidden. The human animation remains visible as context.
Both arms still use the same shoulder-relative wrist XYZ in rotating torso axes,
part-length normalization, 30 Hz sampling, half-speed source playback and
existing joint/speed limits. Therefore arm joint commands match the original
version exactly, while their world positions differ because the robot torso is
now stationary. Head and torso terms are excluded from the arms-only search and
error summaries.

To regenerate into a fresh folder, add `--arms-only` to the command above. Use
an arms-only preview component for these files; the player checks that the data
and scene modes agree. The arms-only manifest records its active groups and
neutral channels. `preservation_check.json` verifies the original output files
were unchanged, that source human frames and arm commands match, and that every
non-arm command is zero.


## Additional human motion choices

The original Open Comparison now reads `catalog.json` from its data folder and
has nine choices. The original Quiet, Typical, Active files and their manifest
are unchanged. Six additional ten-second BEAT2 sections were selected from the
raw recordings already on the Mac and exported under `extra_motions_20261207`:

| Choice | BEAT2 source | Source time |
| --- | --- | --- |
| Left-arm motion | 1_wayne_0_111_111 | 40–50 s |
| Right-arm motion | 1_wayne_0_111_111 | 50–60 s |
| Both arms | 1_wayne_0_111_111 | 15–25 s |
| Direction changes | 1_wayne_0_65_65 | 20–30 s |
| Head movement | 1_wayne_0_111_111 | 5–15 s |
| Torso movement | 1_wayne_0_65_65 | 5–15 s |

Each plays for 20 seconds at 0.5×. These names describe how sections were ranked
within the local candidate pool, rather than ground-truth action labels. They
are additional sections of the existing recordings, not six new subjects.
Selection scores use normalized wrist activity, direction reversals/acceleration,
head-vector variation and torso-rotation variation. Selected ten-second
intervals do not overlap in their interiors; adjacent sections may share the
boundary interpolation frame. The selection and provenance are in `selection.json`.

In Unity, stop Play and reopen **CommU > Direct IK > Open Comparison**, then Play
and click **Choose motion (9)**. Each row includes its source and time interval.
The arms-only version retains its three existing choices through the fallback
catalog; its motion files are unchanged. Catalog-free older folders also retain
Quiet, Typical and Active.

To reproduce the extra library against a fresh three-clip comparison folder:

```sh
python -m ace_retargeting.direct_ik_library \
  --raw dataset/direct_ik_source \
  --comparison outputs/ace_retargeting/direct_ik_fresh_comparison \
  --reference outputs/ace_retargeting/reference_pose_commu_20261207/neutral_pose_fit.json
```

This command refuses to overwrite an existing extra library or catalog.
