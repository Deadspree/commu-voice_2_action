# CommU Motion VAE pretraining with TensorBoard (V2)

V2 adds a latent input to **every expert layer** and Motion VAE sequence training
with scheduled sampling. It retains ACE's four 512-unit LeakyReLU encoder layers,
eight 512-unit experts and 32D latent, together with our unchanged 40D CommU state.

**Existing V1 checkpoints still evaluate/export unchanged. They cannot resume V2
training:** later expert-layer inputs grew from 512 to 544 channels. Start a fresh
run with the same prepared dataset; no recollection or preparation is needed.
The existing 200-epoch model and its run artifacts are preserved.

## Quick start

Use the existing Conda environment. These commands assume the repository root:

```bash
cd /Users/lequangminh/Documents/Works/commu-voice_2_action
conda activate commu-voice-2-action
```

No new Python dependencies are required beyond the existing requirements. Do not
reinstall the repository's CUDA-pinned requirements wholesale on this Mac.

1. In the existing Unity project, choose **CommU → Motion Prior → Open collection
   scene**, then press Play. Enable **Gizmos** in the Scene/Game views to see small
   base, torso, head and hand markers and base/torso orientation axes. Both front
   and side cameras are provided. Validate their positions before starting.
2. Click **Start 5,000-frame pilot**. The collector is idle until clicked. Raw
   recordings go to `dataset/robot_motion_prior/raw/<UTC session>/`. The Inspector
   exposes the collection settings. To use the JSON configuration instead, invoke
   the component context menu **Load collection.json configuration** before starting.
   `stepsPerUpdate > 1` accelerates simulation while retaining every fixed-time sample.
3. Prepare one accepted session, then train:

```bash
python -m robot_motion_prior.prepare_dataset \
  --raw dataset/robot_motion_prior/raw/<session> \
  --output dataset/robot_motion_prior/processed/pilot
python -m robot_motion_prior.train --data dataset/robot_motion_prior/processed/pilot
tensorboard --logdir outputs/robot_motion_prior
```

Open the localhost URL printed by TensorBoard. Key summaries are:

- `train/step/reconstruction_mse` and `train/epoch/reconstruction_mse`.
- `schedule/teacher_probability`, `schedule/prediction_feedback_fraction`, and
  `schedule/learning_rate`; the phase also appears as a text summary.
- `validation/reconstruction_mse` and `validation/reconstruction_norm` for one-step
  posterior-mean reconstruction, with persistence baselines and physical errors.
- **`validation/sequence/reconstruction_mse`** for eight-step, predicted-feedback
  validation; this selects `best.pt`.
- `rollout/*` for fixed recorded-transition latents and `rollout_feedback/*` for
  posterior re-encoding conditioned on each predicted state.

The default curriculum is **180 epochs: 20 teacher-forced + 20 scheduled + 140
fully autoregressive**. Each window has eight per-step optimizer updates, with
feedback detached between steps. Training every overlapping window does more
work per epoch than V1's single-transition training. Early stopping is disabled by
default so it cannot stop before scheduled sampling or the final phase.

Resume and evaluate a selected run:

```bash
python -m robot_motion_prior.train --resume outputs/robot_motion_prior/<run>/checkpoints/last.pt
python -m robot_motion_prior.evaluate --checkpoint outputs/robot_motion_prior/<run>/checkpoints/best.pt
python -m robot_motion_prior.export_unity \
  --checkpoint outputs/robot_motion_prior/<run>/checkpoints/best.pt \
  --output outputs/robot_motion_prior/<run>/unity_playback
```

`--resume` supports **V2 checkpoints only** and restores optimizer, RNG, global
step and curriculum position. `--epochs` changes only the total stopping limit;
it does not rescale the configured curriculum or learning-rate decay horizon.
Use the default 180-epoch configuration for a full run. A shortened smoke run does
not complete the published curriculum. Extending past the decay horizon requires
an intentional new configuration, rather than silently continuing at zero LR.

4. Choose **CommU → Motion Prior → Open evaluation scene**, press Play, paste the
   exported `comparison.json` path, and click **Load**. Recorded and reconstructed
   robots share Play/Pause and a frame slider. Marker gizmos show predicted
   positions and their differences from geometry measured after applying predicted
   joint angles. Click **Measure all frames** to save `unity_geometry_metrics.json`.
   Raw joint-limit violations are counted before Unity clamps playback angles.
   Both 14-angle CSVs are also compatible with the existing controller's CSV player;
   the five facial channels stay neutral.
The exporter supports three explicitly named tests:

| `--mode` | Previous state sent to encoder | Previous state sent to decoder |
| --- | --- | --- |
| `reconstruction` (default) | Recorded | Recorded |
| `rollout` | Recorded | Predicted |
| `feedback_rollout` | Predicted | Predicted |

All three use the recorded next state in the encoder to infer a posterior latent;
these are **reconstruction tests, not unconditional generation**. The default
`rollout` mode keeps the old diagnostic comparable with existing V1 exports.
`feedback_rollout` matches the conditioning used in scheduled-sampling training.
Both feedback modes also use posterior means for deterministic evaluation. Their
five-second reports and full-trajectory Unity exports have different durations by
design. Evaluation saves both reports separately, plus the fixed eight-step
sequence protocol and MSE. No output clamping or FK correction is applied to
model-state metrics; Unity clamps playback angles and reports raw violations.

5. Review pilot replay, frame conventions, self-intersections, and errors. Only then
   collect the 200,000-frame main session with the separate button, prepare it into
   a **new** dataset directory, and train a new run with the default architecture.

Preparation refuses partial recordings, inconsistent frames, changed rig settings,
nonuniform timestamps, joint-limit violations, or overwriting an existing dataset.
Choose one session at a time: recursively combining pilot and main collections
with the same seeds would duplicate trajectories across splits. Do not mix them.
Prepared-file hashes and disjoint trajectory splits are checked during loading;
resume/evaluation require the checkpoint's original dataset/schema/normalization.

An interrupted collection keeps its current trajectory marked incomplete. Prepare
only completed accepted trajectories in a separate directory, or collect again.
Checkpoint resume restores model/optimizer and RNG states at epoch boundaries;
`interrupted.pt` preserves the current weights and step, but an interrupted epoch
restarts its batches rather than recovering a mid-epoch cursor. Use `last.pt` for
an exact completed-epoch continuation. Only load locally trusted checkpoints.

## Verification

```bash
python -m unittest discover -s robot_motion_prior/tests -t . -v
```

Tests cover the unchanged frame invariants and dataset checks, latent injection
at all three expert layers, parameter blending, explicit MSE/KL reductions,
eight-step windows and boundaries, teacher/mixed/autoregressive feedback, encoder
conditioning, detached feedback, per-step optimizer updates, curriculum/LR
endpoints, deterministic resume across phase transitions, TensorBoard events,
V1 checkpoint compatibility, V2 evaluation and all three Unity export modes.

The existing Unity validation entrypoints remain `MotionPriorSetup.Validate` and
`MotionPriorSetup.ValidatePlayback`. Run them in an isolated project copy because
they create dedicated scenes. V2 does not change Unity collection or the 40D schema.
The historical `implementation_smoke` run is a V1 two-epoch pipeline check, not a
trained V2 model. New V2 checks use separate artifacts and never replace it.

## Source fidelity and intentional adaptations

ACE specifies encoder `[512,512,512,512]` with LeakyReLU, latent 32, and a MANN
with eight experts and hidden width 512. We keep those sizes and CommU's agreed
representation. Motion VAE supplies the decoder's repeated latent input and the
sequence-training method, not its original six-expert / 256-unit encoder sizes.

Primary sources:

- [ACE, Sections 4, 6.2, 6.4 and 7.1](https://easypapersniper.github.io/projects/ACE/ACE_paper.pdf).
- [Motion VAE, Sections 3.2–3.4](https://www.cs.ubc.ca/~van/papers/2020-TOG-MVAE/2020-TOG-MVAE.pdf).
- [Author model code, inspected commit](https://github.com/electronicarts/character-motion-vaes/blob/3417d5b7a897d0cb222218d3bb320e76e8119274/vae_motion/models.py).
- [Author trainer, inspected commit](https://github.com/electronicarts/character-motion-vaes/blob/3417d5b7a897d0cb222218d3bb320e76e8119274/vae_motion/train_mvae.py).

The published paper and current author code have different settings. We choose
the **paper's** gate width 256 (code: 64), β=0.2 (code: 1.0), 140 student epochs
(code: 100), and final learning rate zero (code: 1e-7). The author code establishes
that KL is averaged across latent dimensions and batch, the encoder uses the
current feedback condition, feedback is detached, and Adam updates occur at each
rollout step. The schedule here interpolates per optimizer step during the ramp;
the inspected code uses one probability per epoch. Each feedback choice is a
single Bernoulli draw shared by the batch, following that code.

Retained explicit defaults not specified by ACE: LeakyReLU slope 0.01, log-variance
clamp [-10,5], Xavier-uniform/zero-bias initialization, no dropout, gradient clip
1.0, and training-only normalization with standard-deviation floor 1e-6. A fixed
1024-window validation subset and best-feedback-MSE checkpoint selection are our
evaluation choices. This is an ACE-sized Motion VAE adaptation, not a claim that
these are ACE's unpublished hyperparameters. The source contract is also saved in
`configs/motion_vae_sources.json`.

## Marker placement and reference frames

Use these initial marker offsets from the accepted revised visualization. Values
are local to the listed parent, in the existing Unity model's units. They are
approximate anatomical placements, not physical measurements in metres.

| Marker | Unity parent | Initial local position |
| --- | --- | --- |
| Base root | `Base_C` | `(0, 1.08004, 0)` |
| Torso reference | `Body_C` | `(0, 2.55, 0)` |
| Head reference | `Face_C` | `(0, 2.15, -0.14)` |
| Left hand reference | `Arm_L_C` | `(1.53253, -4.38327, 0.04293)` |
| Right hand reference | `Arm_R_C` | `(-1.53253, -4.38327, 0.04293)` |

The root is at the **centre of the stationary base**, not the waist pivot or the
ground. The head point is **inside the head at approximately eye height**, not
on the crown. The torso point is inside the chest. The hand points include the
accepted slight forward adjustment. Display small coloured gizmos in front and
side views to validate placement before recording.

Create these markers on the dedicated collection/evaluation scene instances.
Their initial local rotations are identity: the base marker inherits `Base_C`
orientation, and the torso marker inherits `Body_C` orientation. Marker orientations
must follow the actual transforms, not be estimated from a vector joining two
marker positions. The torso origin alone does not define its orientation.

- Torso position and orientation are measured relative to the base frame.
- Head and hand positions are measured relative to the torso origin, using axes
  that rotate with the torso.
- Retain torso orientation separately so rigid torso rotation remains observable.
- Record root-to-torso and torso-to-endpoint relationships; no ground reference.

### Required orientation and transform recording

**Both base and torso reference orientations must be saved.** Do not retain only
positions or only a derived relative quaternion. This is required to reproduce
coordinate conversions and later process BEAT2 consistently.

For notation, `W` is Unity world, `B` is base, and `T` is torso. `R_WB` maps a
base-frame vector to world coordinates; `R_WT` maps a torso-frame vector to world
coordinates. Quaternions are stored in explicit `xyzw` order.

Save these fixed quantities in each recording's JSON metadata:

- `base_world_position`: actual base marker world position at recording start.
- `base_world_orientation_xyzw`: actual base marker world orientation, including
  inherited prefab/scene rotations; do not assume identity.
- All marker parent names, local positions, and local orientations.
- Joint names/order and actual controller-to-transform mapping.
- Source coordinate convention, model-unit declaration, fixed timestep, frame
  rate, rig identifier, collection configuration, seed, and schema version.
- Canonical axis-conversion matrix and quaternion convention.
- Fixed neutral base-to-head distance used as the spatial reference length.

Save these quantities for **every sampled frame** in raw data:

- Trajectory ID, frame index, simulated timestamp, and nine applied joint angles.
- `torso_world_position` and `torso_world_orientation_xyzw`.
- `torso_base_position` and `torso_base_orientation_xyzw`.
- World positions of the head, left hand, and right hand markers.
- Torso-local positions of those three endpoints.

Check that the base pose stays constant during collection. If it changes, stop
that trajectory with a diagnostic; do not silently continue using stale metadata.
The metadata pose plus per-frame torso transforms must permit reconstruction of
all saved relative transforms.

Calculate relative quantities before canonical conversion:

```text
p_BT = transpose(R_WB) * (p_WT - p_WB)
R_BT = transpose(R_WB) * R_WT
q_BT = inverse(q_WB) * q_WT
r_i  = transpose(R_WT) * (p_Wi - p_WT)
```

Here `r_i` is the head/hand coordinate in the moving torso frame. Its velocity is
the derivative of `r_i`, not world velocity merely rotated into torso axes.

Raw world transforms retain Unity's convention. Prepared states use a documented
right-handed convention: X forward, Y left, Z up. For a Unity-local vector ordered
as right/up/forward, the conversion is `[z, -x, y]`. Convert relative rotations by
basis conjugation (`R_canonical = C * R_unity * inverse(C)`), not by permuting
quaternion components. Apply the same conversion to positions and velocities.

### BEAT2 compatibility requirements

Later, reconstruct complete SMPL-X transforms through the joint hierarchy:

| Robot reference | BEAT2/SMPL-X reference |
| --- | --- |
| Base root | Pelvis, joint `0` |
| Torso reference | Spine 3, joint `9` |
| Left hand reference | Left wrist, joint `20` |
| Right hand reference | Right wrist, joint `21` |
| Head reference | Head joint, joint `15` |

Retain the human pelvis and Spine 3 positions **and orientations for every frame**.
The pelvis moves, unlike CommU's fixed base, so its transform is not constant
metadata. Use the pelvis transform as the human root frame and Spine 3's full
composed orientation as the human torso frame:

```text
p_pelvis_chest = transpose(R_pelvis) * (p_spine3 - p_pelvis)
R_pelvis_chest = transpose(R_pelvis) * R_spine3
r_human_i     = transpose(R_spine3) * (p_human_i - p_spine3)
```

Spine 3's stored local joint rotation alone is insufficient: compose its ancestors
to obtain the orientation in the coordinates used for positions. Match axis
conventions, units/scaling, endpoint ordering, quaternion conventions, and velocity
definitions to the robot schema. Human and robot endpoint locations remain an
explicit correspondence, not an assumption of identical anatomy. Human-data
processing and GAN correspondence losses are a later implementation phase.

## Robot state: 40 dimensions

| Component, in this order | Dimensions |
| --- | --- |
| Nine body-joint angles | 9 |
| Torso position relative to base | 3 |
| Torso orientation relative to base, quaternion `xyzw` | 4 |
| Torso linear velocity in base coordinates | 3 |
| Torso angular velocity in base coordinates | 3 |
| Left hand, right hand, head positions in torso coordinates | 9 |
| Derivatives of those torso-local endpoint coordinates | 9 |
| **Total** | **40** |

Joint order: body yaw, body pitch, right arm pitch, right arm roll, left arm pitch,
left arm roll, head pitch, head yaw, head roll (existing controller indices 0–8).
Use radians and seconds. Maintain quaternion sign continuity per trajectory.
Individual joint velocities are not model inputs; optional diagnostics may record
them. The fixed base orientation is metadata, not another state channel, so
recording it does **not** increase the state dimension.

Preserve raw model-unit geometry. Divide spatial positions and linear velocities
by the saved neutral base-to-head length before statistical normalization. Do not
scale angular quantities by body length. Fit channel means/stds on training data
only, with standard-deviation floor `1e-6`.

The schema must specify every channel's order, frame, units, scaling, and velocity
definition. The same schema and normalization accompany every checkpoint and will
be mandatory during later GAN training.

## Unity collection and dataset preparation

Create dedicated collection and evaluation scenes. In the collection scene, the
collector exclusively owns the existing joint controller. Disable webcam receivers,
conversation playback, gamepad overrides, automatic gaze, and image collection.
Hold the five facial channels neutral.

Read allowed ranges directly from
`CS_JointLimitDefinition.DefaultLimits`; do not introduce narrower ranges:

| Joint | Range in degrees |
| --- | --- |
| Body yaw | -20 to 20 |
| Body pitch | -90 to 90 |
| Right/left arm pitch | -180 to 180 |
| Right arm roll | -30 to 15 |
| Left arm roll | -15 to 30 |
| Head pitch | -12 to 12 |
| Head yaw | -10 to 10 |
| Head roll | -20 to 20 |

Preserve the existing actual controller behavior. Its torso X/Y assignments differ
from the yaw/pitch axis labels in the limit metadata; document the mapping and
measure resulting transforms rather than silently changing it.

Generate bounded minimum-jerk transitions at **30 Hz simulated time**. Sample
initial durations uniformly from 1–4 seconds and extend durations to limit peak
generated speed to configurable collection defaults: torso 45 degrees/s, arms
90 degrees/s, head 30 degrees/s. These are generation defaults, not hardware specs.
Sample movement groups with probabilities 70% multiple groups, 20% one group, 10%
one joint. Add a 0.2–0.8 second hold after 15% of transitions. Interpolate bounded
scalar angles directly; do not wrap across +/-180 degrees.

Apply each sample, then record applied angles and marker transforms. Accelerated
simulation must not drop samples. Record 5,000 pilot frames, verify marker/frame
behavior and replay, then collect 200,000 main frames in independently seeded
trajectories of at most 400 frames.

Store raw numeric CSV trajectories plus JSON metadata. Prepare compressed NumPy
trajectories and adjacent-state pairs. Derive velocities from simulated timestamps
using central differences internally and one-sided differences at boundaries;
use quaternion relative rotations/logarithms for angular velocity in the base
frame, not Euler-angle differences. Reject malformed trajectories and never join
states across trajectory boundaries.

Split complete trajectories 80/10/10 with seed `42`. Fit normalization only on the
training split. Enforce finite-value and joint-limit checks. Report collision
validation as unavailable unless validated collision geometry exists; visually
review self-intersections before accepting the dataset.

## Models and training

```text
Encoder (ACE):
  [previous state 40, recorded next state 40]
    -> 512 -> 512 -> 512 -> 512  (LeakyReLU 0.01)
    -> Gaussian mean 32 and log-variance 32 -> sampled z 32

Gate (Motion VAE paper):
  [z 32, current condition 40] -> 256 -> 256 -> 8
  ELU hidden activations, softmax expert coefficients

Expert-parameter-blended decoder (8 experts, hidden width 512):
  [z 32, condition 40] -> 512  (ELU)
  [z 32, hidden 512]   -> 512  (ELU)
  [z 32, hidden 512]   -> 40   (linear)
```

The same eight gate coefficients blend weights/biases at each layer before
activation. All 40 state channels are reconstructed directly. Body/marker
representation, coordinate frames and prepared-data normalization are unchanged.

Each training item is nine consecutive states, representing **eight transitions**.
Every valid start index is shuffled per epoch. Windows do not cross trajectories
or splits; no padding or sequence wrapping is used, and incomplete batches are
dropped, following the reference sampler.

At each step, both encoder and decoder receive the current condition. The encoder
also receives the recorded target next state; training samples its Gaussian
posterior. After each prediction, choose its detached value or the recorded target
as the following step's condition, using the teacher probability. Optimize that
step's loss immediately. There is no backpropagation across the eight-step chain,
no angle clamping, quaternion normalization, or FK projection in feedback.

| Phase | Epochs | Teacher probability |
| --- | --- | --- |
| Teacher-forced | 1–20 | 1 |
| Scheduled sampling | 21–40 | Linear 1 -> 0 over optimizer steps |
| Autoregressive | 41–180 | 0 |

The objective is **mean squared error on standardized state channels + 0.2 × KL**.
KL is averaged over batch **and** latent channels, following the author code's
reduction. This replaces V1's unsquared L2 norm plus latent-summed KL/warmup; old
and new total losses are not directly comparable. Both versions' evaluators keep
one-step reconstruction norm and physical errors for comparisons.

Adam starts at 1e-4 and decays linearly to zero over 180 epochs; the first update
uses the initial rate and the last scheduled update uses the final rate. Batch
size is 64, betas (0.9,0.999), epsilon 1e-8, weight decay zero. Seed is 42, gradient
clip is 1.0, and early stopping is disabled by default. Optional early stopping
can act only in the final autoregressive phase, with its counter reset at phase
changes. Use CPU or CUDA through the existing Conda environment.

Every epoch evaluates all one-step validation pairs and a fixed, seeded subset of
up to 1024 eight-step validation windows. Sequence validation uses posterior means,
predicted-state feedback, and re-encodes the current prediction with the recorded
target. `validation_protocol.json` identifies each selected trajectory/start.
`best.pt` minimizes this feedback-sequence MSE; `last.pt` records the latest epoch.
Checkpoint metadata records architecture version, phase, and whether the full
configured curriculum has completed. A best checkpoint can precede the final
phase; use the metadata rather than assuming its filename certifies completion.

The default config contains `max_batches_per_epoch: null` for complete training.
A finite cap is for explicitly labelled smoke checks only. Validation-window caps
can be set to null for exhaustive sequence evaluation. These caps never change
trajectory splits or fit a new normalizer.

## TensorBoard and run artifacts

Use `torch.utils.tensorboard.SummaryWriter`. TensorBoard is already in repository
requirements. Save events under `outputs/robot_motion_prior/<run_id>/tensorboard/`.

| Frequency | Log |
| --- | --- |
| Every 100 training steps | Total/MSE/KL losses, teacher probability, KL coefficient, learning rate, gradient norm before clipping |
| Every epoch | Train/validation MSE, feedback-sequence MSE, curriculum phase, per-joint angle MAE, torso orientation error, torso/endpoint position and velocity errors, persistence baseline |
| Every 10 epochs and final evaluation | Latent mean/std and posterior-variance histograms; MANN gate weights, average expert weights and gate entropy |
| Every 10 epochs and final evaluation | Fixed held-out five-second rollout errors, limit violations, invalid outputs, acceleration/jerk summaries |
| Every 10 epochs and final evaluation | Recorded/reconstructed joint and keypoint trajectory figures |

Keep diagnostic validation clips fixed across epochs. Save configuration, complete
state/frame schema, dataset/split identifiers, software versions, and available Git
revision as text summaries and run files. Persist epoch/global step; resume in the
same run directory and purge superseded event steps. Flush every ten seconds and
close the writer on normal exit, interruption, and exceptions.

From the existing Conda environment:

```bash
tensorboard --logdir outputs/robot_motion_prior
```

Checkpoint bundles contain encoder/prior weights, optimizer state, epoch/global
step, RNG state, configuration, normalization, schema, and dataset/split identity.

## Evaluation and acceptance

Report joint-angle MAE in degrees, torso orientation angular error, torso/endpoint
position and velocity errors, and comparison against copying the previous state.
Report moving-frame results separately. Evaluate five-second reconstruction
rollouts with held-out encoded latent sequences and predicted-state feedback.
Check latent sensitivity/collapse, raw limits, invalid quaternions, acceleration,
and jerk.

Compare predicted endpoint positions with positions measured in Unity after
applying predicted joint angles. This is initially an evaluation metric, not an
added FK training loss. Report raw errors before playback clamping or quaternion
normalization. Normalize quaternions only for orientation interpretation/playback,
and flag near-zero invalid predictions instead of masking them.

Provide recorded/reconstructed CommU instances in the evaluation scene with shared
timeline, coloured markers, pause/scrub controls, and positional-error overlays.
Export existing 14-angle playback files with neutral facial channels.

Acceptance checks:

- Front/side gizmos match the accepted revised marker layout.
- Base stays fixed; markers follow the correct links.
- Base world orientation and torso world/relative orientations are actually present
  in recording files, with documented conventions.
- Reconstruct saved relative transforms from raw transforms and recover the same
  positions/orientations within numeric tolerance.
- A common global rigid transform does not change the relative state.
- Rigid torso rotation changes torso orientation but preserves unchanged local
  endpoint geometry; independent head/arm motion changes the correct local vectors.
- Quaternion sign flips do not produce angular-velocity spikes.
- Fixed-timestep collection, sequence boundaries, and trajectory-level splits are
  reproducible and do not leak adjacent transitions.
- Normalization, frame conversion, MANN blending, and checkpoint resume round-trip
  correctly.
- TensorBoard contains expected finite summaries and coherent resumed steps.
- Pilot trajectories replay accurately before full collection.
- Prior beats persistence on held-out moving frames; both labelled rollout and visual-comparison
  results are recorded before declaring it ready for GAN integration.

## Implementation layout

Paths below are relative to this existing repository.

```text
robot_motion_prior/
    README.md
    configs/                  collection, state schema, training defaults
    models/                   encoder, MANN, motion-prior wrapper
    state.py
    normalization.py
    dataset.py
    prepare_dataset.py
    train.py
    sequence_training.py      curriculum, feedback and sequence validation
    evaluate.py
    export_unity.py
    logging.py                TensorBoard and resume handling
    tests/

simulation/unity/commu/Assets/CommU/MotionPrior/
    marker/frame definitions, collector, trajectory generator,
    recorder, comparison playback and editor validation

simulation/unity/commu/Assets/Scenes/
    MotionPriorCollection.unity
    MotionPriorEvaluation.unity

dataset/robot_motion_prior/                    # generated; ignored
outputs/robot_motion_prior/<run_id>/           # generated; ignored
    config.yaml
    state_schema.json
    normalization.json
    dataset_manifest.json
    checkpoints/
    tensorboard/
    metrics.json
    figures/
    unity_playback/
```

CLI entrypoints: dataset preparation, training (including resume),
evaluation, and Unity export via `python -m robot_motion_prior.<command>` from the
repository root. Declare any new dependencies in repository `requirements.txt`
without unnecessarily changing installed packages.

Implementation order: markers/schema and transform-recording validation -> pilot
collection/replay -> dataset preparation -> models/TensorBoard -> pilot training
and evaluation -> full collection/training -> GAN handoff.

During later GAN training, load this same prior, schema, and normalization. Freeze
the prior's parameters but retain gradients through it to train the translator.
The encoder and discriminator are not required for final retargeting inference.

## Lab server

See [LAB_SERVER.md](LAB_SERVER.md) for the prepared A6000 server environment, verified data transfer, CUDA preflight, persistent tmux launcher and TensorBoard tunnel.

## Velocity audit and KL experiments

See [VELOCITY_KL_EXPERIMENTS.md](VELOCITY_KL_EXPERIMENTS.md) for the read-only velocity-consistency diagnostic and the matched beta 0.2/0.05/0.01 lab runs. The experiments keep the existing 180-epoch training method and CommU state; only beta changes between variants.

## Decoder-only Unity testbench

See [TESTBENCH.md](TESTBENCH.md) for the prepared beta=0.01 best-checkpoint
coverage, latent-goal control and 20-second stability probes. Open the top menu
**CommU → Motion Prior → Open prior testbench**, enter Play mode, then click
Play in the Game view. This uses its own scene and runs without recorded futures.


## 400,000-frame extension (2026-11-23)

The current raw session `dataset/robot_motion_prior/raw/20261119T0928026216910Z`
now contains the original 200,000 frames plus 200,000 random-reversal frames.
Original trajectories 00000–00499 are unchanged; new trajectories are 00500–00833.
The combined prepared training dataset is
`dataset/robot_motion_prior/processed/extended_400k`. The original prepared
`processed/pilot` stays intact because existing checkpoints require its exact
manifest and normalization. Use `extended_400k` for the next training run.

The original raw data snapshot and preservation hashes are in
`dataset/robot_motion_prior/snapshots/main_200k_before_reversals/`.
All existing checkpoints remain unchanged. Original trajectory split membership
is retained in the extended dataset; only new trajectories receive new split
assignments. Normalization is fitted to the combined training split only.
`dataset/robot_motion_prior/extension_400k_report.json` records counts and checks.

The extension uses `configs/collection_reversals.json`, seed 2301123, 30 Hz,
600-frame trajectories (20 seconds; the last has 200 frames). It balances
right-only, left-only, both arms, arms with torso, and full-body trajectories.
Targets reverse the previous joint direction with 70% probability when possible,
with random excursion sizes and no added hold. Quintic transitions reach zero
velocity at each target: these are smooth reversals, not instantaneous switches
of velocity. Duration is increased to respect existing speed bounds of
45/90/30 degrees per second for torso/arms/head and chosen acceleration bounds
of 180/360/120 degrees per second squared. These are kinematic collection bounds,
not verified hardware specifications; collision and dynamics are not validated.
The legacy random-pose collector remains the default unless `randomReversals`
is enabled. The new Game-view button records extension candidates; appending a
future session requires validating it, choosing a fresh seed and retaining split
provenance. Do not recursively include staging copies in dataset preparation.

No retraining was started by collection. For a controlled comparison, train a
new prior run with the same beta=0.01 configuration and evaluate both checkpoints
on the unchanged original held-out trajectories as well as the new reversal test
trajectories. Updating the frozen prior for GAN use will require a new GAN run.

## Separate 32-step beta=0.01 experiment (7 December 2026)

`configs/lab_server_32step_beta001.yaml` keeps the previous 400k 20/20/140
configuration (180 epochs, batch 64, seed 42, beta 0.01, Adam, architecture,
state schema and normalizer). Only the training horizon changes from 8 to 32;
optional long-rollout diagnostics are added. This is a fresh run, not a resume
or overwrite of either existing 400k checkpoint. Feedback remains detached
between the 32 per-step optimizer updates. Longer windows change the number
of valid windows and total optimizer updates per epoch.

The ordinary `best.pt` still minimizes `validation/sequence/reconstruction_mse`,
now over 32 predicted steps. Compare different horizons using common diagnostics,
not that scalar alone. `last.pt` stores each completed epoch. An additional
`best_rollout_5s.pt` minimizes whole-rollout joint MAE among evaluated trained
epochs with no nonfinite clips; this does not impose hard joint limits.

At initialization and every epoch, five-second posterior reconstruction is
measured on 1,024 fixed validation windows (seed 42, 151 recorded states each).
Only the initial feedback state is recorded. All 40 predicted channels feed
back for 150 steps, without clamping, quaternion repair, FK projection, resets,
or eight-step re-seeding. The encoder still sees the recorded next state:
this is a reconstruction diagnostic, not autonomous or GAN generation.
Diagnostic loading uses a separate RNG so it does not alter training shuffles.

TensorBoard tags under `validation/rollout_5s/` include:

- `at_5s/mae_deg/<joint>`, `at_5s/rmse_deg/<joint>` and median/p95 errors.
- The same per-joint errors at 1, 2, 3 and 4 seconds.
- Whole-rollout `mean_joint_mae_deg` and per-joint `mae_deg/<joint>`.
- `nonfinite_rollout_count`, `nonfinite_rollout_fraction`,
  `complete_rollout_fraction` and `joint_limit_violation_fraction`.
- `log10_1plus/` companions expose very large errors within TensorBoard's
  float32 scalar format; JSON retains the full finite numeric values.

Nonfinite clips are marked failed and stop. Later errors are conditional on
remaining finite clips; counts are logged explicitly and large finite errors
are never removed. Exact per-epoch results and growth curves are saved under
`rollout_5s/`; figures are logged at initialization and every ten epochs.
`rollout_5s_protocol.json` records clip names, starts and coordinate conventions.
