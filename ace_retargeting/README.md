# ACE human-to-CommU GAN

The generator maps the current human state and previous robot state into the
32D latent of the frozen **beta=0.01, epoch 63** prior. The discriminator sees
robot transitions. The VAE encoder is unused; gradients through the frozen
MANN to the generator stay enabled. No prior weights or Unity tracking scenes
are modified.

## Confirmed frames and representation

The user's full hierarchy is implemented: **pelvis -> Spine3 -> wrists/head**.
The pelvis follows full human rotation, including tilt; it is always Spine3's
reference. Spine3's full rotating frame is always the endpoint reference.
There is no ground root, ground-height feature or world travel channel.

```
chest_position = R_pelvis.T @ (p_Spine3 - p_pelvis)
chest_rotation = R_pelvis.T @ R_Spine3
endpoint = R_Spine3.T @ (p_endpoint - p_Spine3)
```

Global translation/rotation therefore cancels, while chest motion relative to
pelvis remains. This intentionally differs from ACE's upright heading frame.
SMPL-X skeleton indices: pelvis 0, Spine3 9, left/right wrists 20/21, head 15.
FK uses each subject's betas and the existing neutral SMPL-X asset. Expressions,
fingers, foot correspondence and audio are excluded.

Human state: **97D**, first 22 body-joint positions in pelvis coordinates (66),
then a shared 31D torso/endpoint layout. Robot state remains **40D** unchanged.

| Human slice | Meaning |
| --- | --- |
| 0:66 | 22 pelvis-local joint positions |
| 66:69 | Spine3 position relative to pelvis |
| 69:73 | Spine3 orientation relative to pelvis, xyzw |
| 73:76 | Derivative of pelvis-local Spine3 position |
| 76:79 | Relative Spine3 angular velocity, pelvis axes |
| 79:88 | Left/right wrist and head positions in Spine3 frame |
| 88:97 | Derivatives of those rotating-frame coordinates |

SMPL-X right/up/forward maps to canonical Xforward/Yleft/Zup with
C=[[0,0,1],[-1,0,0],[0,1,0]]. Quaternions use C R C.T: C includes a reflection,
so conjugation by a quaternion rotation is insufficient. Neutral SMPL-X body
frames align at zero pose. Spatial values divide by neutral pelvis-to-head-joint
length, while robot scaling stays neutral base-to-head length. Angular velocity
is rad/s. Interior derivatives use central differences; endpoints one-sided.
Full schema, model hash and normalization are recorded in the prepared manifest.

## Paper settings versus project choices

ACE Sections 5 and 6.4: G has three 512-unit LeakyReLU layers; D has three
512-unit SiLU layers; latent is 32D. Logistic discriminator loss, non-saturating
adversarial G loss, feature Euclidean norm, and real-sample probability-gradient
penalty (0.1 / 2). Adam is used. Logits/softplus provide stable equivalent BCE.
No cycle loss, WGAN objective or latent clipping is added.

Project adaptations: manual left/right/head correspondence; torso position,
orientation, linear/angular velocity and torso-local endpoint positions replace
the ground-root feature list. Endpoint velocities are inputs but not feature-loss
terms. Feature loss uses body-length-normalized physical values, not standardized
states; quaternion q/-q signs are aligned. Human input uses 22 joints rather
than the paper's original 17. Prior outputs are fed back raw without clamping,
FK projection or quaternion repair.

ACE does not publish all optimizer numbers or rollout mechanics. Our choices are
explicit in config.json: LR 1e-4, Adam betas 0.9/0.999, batch 64, loss weights
adversarial/feature 1/10, eight-step human windows, alternating one D/G update
pair per step, detached generated feedback. LeakyReLU slope 0.01 and PyTorch
Linear initialization are choices, not claimed paper settings.

Unpaired robot transitions are sampled from training data. Each human window
initializes from a sampled real robot state, then feeds back predictions. Human
windows never cross clip boundaries. Official BEAT2 train/val/test splits are
preserved; additional clips excluded. Normalization uses training human states
only. Data and prior hashes are checked.

## Lab setup

Repo: /home/minh/Works/commu-voice_2_action
Python: /home/minh/miniforge3/envs/commu-voice-2-action/bin/python

Official source: https://huggingface.co/datasets/haiyangliu0/BEAT2
Revision: 8689ecb43513ba31964fd60e0ca69be02d3b0872
English motion-only download: about 7.94 GiB, no audio/video. Download provenance
is saved. Existing partial downloads are retained, with HTTP retries and two workers.

```
dataset/BEAT2/                       raw motion and official split table
dataset/ace_human/assets/            existing neutral SMPL-X model
dataset/ace_human/beat2_v1/           full processed data and manifest
dataset/ace_human/smoke_v1/           six-trajectory partial preflight data
outputs/ace_retargeting/setup.log
outputs/ace_retargeting/setup.exit   0 only after full setup succeeds
outputs/ace_retargeting/preflight_v1/ partial CUDA smoke/resume checks
```

The tmux setup job runs `bash ace_retargeting/prepare_lab.sh`: download, full
preprocessing, unit tests, and two-update CUDA smoke test. It does not start
long GAN training. Partial-data smoke models are not accepted trained models.

```bash
ssh -J lab-jump minh@10.0.1.204
cd /home/minh/Works/commu-voice_2_action
tail -n 20 outputs/ace_retargeting/setup.log
cat outputs/ace_retargeting/setup.exit
```

## Start or resume full training

After setup has succeeded:

```bash
bash ace_retargeting/start_lab_training.sh
tmux attach -t commu-ace-gan
```

The launcher preserves existing sessions and creates a fresh run under
outputs/ace_retargeting/gan_<UTC>/. Default budget is **20,000 windows**, each
with eight D/G update pairs: 160,000 generator and discriminator optimizer steps.
This is our budget, not an ACE epoch count. ACE_UPDATES overrides it. Detach using
Ctrl+B then D; a console log persists beside the run directory.

```bash
bash ace_retargeting/start_lab_training.sh --resume /absolute/run/checkpoints/last.pt
```

Resume restores networks, optimizers, RNG, progress and best metric, rejecting
changed configuration/data. Ctrl+C writes interrupted.pt, including updates in
any partial window; resume begins a fresh window from that state. Partial human
data is rejected for full training unless explicitly marked --smoke.

Every 1,000 windows: evaluate fixed held-out human windows (up to 64) using
predicted feedback, log feature error and raw-limit frame fraction, save last.pt.
Best.pt minimizes held-out feedback feature norm, a project selection criterion.
Low feature error alone is not proof of naturalness or stability.

## TensorBoard

```bash
# Lab, separate terminal/session with the Conda environment:
python -m tensorboard.main --logdir outputs/ace_retargeting --host 127.0.0.1 --port 6007
# Mac, separate terminal:
ssh -J lab-jump -N -L 6008:127.0.0.1:6007 minh@10.0.1.204
```

Open http://localhost:6008. The prior's existing port 6006 is separate.
Metrics include G adversarial/feature/total loss, D BCE/total loss, real/fake
probabilities, real-gradient penalty, latent RMS, validation feature norm and
validation raw-limit frame fraction. Setup/smoke runs are explicitly labeled.

## Held-out Unity export after training

```bash
python -m ace_retargeting.export \
  --checkpoint outputs/ace_retargeting/<run>/checkpoints/best.pt \
  --human dataset/ace_human/beat2_v1 \
  --output outputs/ace_retargeting/<run>/unity_test --seconds 10
```

Choose a fresh output folder. Test human trajectory 0 is default; --trajectory
selects another. Initial robot state is validation trajectory 0 frame 0, recorded
in provenance. No future robot states or VAE encoder are used. The comparison is
**zero-code baseline left / human-driven GAN right**, not paired ground truth.
Human states are included for future avatar visualization.

Use Unity's CommU -> Motion Prior -> Open evaluation scene, enter Play and load
comparison.json. This is separate from the three-robot prior testbench. Raw
angles are exported; Unity clamps display. No motor dynamics or automated
self-collision validation is performed.

## Verification

```bash
python -m unittest discover -s ace_retargeting/tests -v
```

Tests cover frozen-prior gradient flow, discriminator detachment, quaternion
sign equivalence, rigid global-frame invariance, full pelvis-rotation cancellation,
and independent Spine3 rotation. Real-data smoke checks generator changes,
bitwise unchanged prior weights, finite validation, resume and inference export.

Reference: https://easypapersniper.github.io/projects/ACE/ACE_paper.pdf

## Synchronized BEAT2 / best / last viewer

See [UNITY_COMPARISON.md](UNITY_COMPARISON.md) for the ready-to-play three-way
comparison, actual Unity geometry metrics, and held-out clip provenance.
Open the top menu **CommU -> ACE -> Open human vs GAN comparison**.

## Active reversal capacity test

See [REVERSAL_TEST.md](REVERSAL_TEST.md) for the prepared GAN versus latent-search
Unity comparison, speed/acceleration audits, and direct joint-space reference.
Open **CommU -> ACE -> Open Active reversal test**. No network was retrained.


## GAN comparison with extended-data priors (24 November 2026)

Suite on lab: `/home/minh/Works/commu-voice_2_action/outputs/ace_retargeting/prior400k_comparison_20261124T013944Z`. Two fresh GANs run in parallel:

| Prior schedule | Prior best epoch | tmux session |
| --- | --- | --- |
| 20/20/140 | 74 | `commu-gan-400k-20_20_140` |
| 30/20/140 | 105 | `commu-gan-400k-30_20_140` |

Each run uses 20,000 batches of 64 eight-step windows (160,000 G and
160,000 D optimizer updates), seed 42, full BEAT2 training data and the combined
400,000-frame robot dataset. Prior weights are frozen; gradients through prior
inputs reach the generator. The exact previously downloaded prior versions are
snapshotted under the suite's `priors/`, protecting the comparison from later
changes to a source best.pt. The suite's `launch_manifest.json` records hashes,
configuration paths and passed two-update preflights (prior unchanged, generator
changed). Main runs start fresh, independently of those preflights.

Dashboard: http://localhost:6010, labels `20_20_140` and `30_20_140`. Server
TensorBoard session: `commu-gan-400k-tensorboard`, remote port 6010. The old
motion-prior dashboard on localhost:6008 remains separate. Checkpoints and
validation are saved every 1,000 batches, with separate best.pt and last.pt
for each run. Compare the same held-out human clips and long rollouts when
reviewing the generated motions. Existing prior/GAN checkpoints are preserved.


## Continuation to 50,000 batches with revised held-out split

Suite: `/home/minh/Works/commu-voice_2_action/outputs/ace_retargeting/prior400k_comparison_20261124T013944Z/resplit50k_20261124T025407Z`. Two separate sessions resume the original
20,000-batch last.pt snapshots, restoring G/D networks, optimizers and RNG.
Targets are 50,000 total batches, with frozen priors and unchanged training
settings. Sessions: `commu-gan-20_20_140-50k-resplit` and
`commu-gan-30_20_140-50k-resplit`. Dashboard: http://localhost:6010.

New dataset: `/home/minh/Works/commu-voice_2_action/dataset/ace_human/beat2_val55_test18_v1`. Train: 1,093 clips / 19.3886 h
(unchanged ordering, bytes and normalization). Validation: 277 clips / 5.4950 h.
Test: 94 clips / 1.8296 h. Whole test recordings move to validation; original
training records never move. Previously inspected Quiet/Typical/Active files
are explicitly assigned to validation, so those Unity clips are now validation
examples under this revised protocol. The original official split remains intact.

This is a custom held-out split, not the original official BEAT2 partition.
Checkpoint migration records the old and new human-manifest hashes and verifies
unchanged training samples and normalization. Only the human manifest identity
and best metric are changed in the resume artifact; best is reset to infinity
because validation membership changed. The trainer's ordinary identity guards
then apply to the revised dataset. Validation still uses 64 fixed eight-step
windows sampled from the larger pool every 1,000 batches, not the entire pool.
The revised validation curves are not directly comparable with old ones.

Original 20,000-batch best.pt, last.pt, config, provenance, final report and log
are preserved under each original run's `archive_20000/`. The original quick
continuations were stopped after split clarification; the final continuation
branches start consistently from those archived 20,000-batch checkpoints. Their
`split_migration.json` and suite `launch_manifest.json` record the exact provenance.


## Endpoint-velocity extension: two fresh 100,000-batch runs

Suite: `/home/minh/Works/commu-voice_2_action/outputs/ace_retargeting/velocity100k_20261124T071902Z`. Sessions:
`commu-gan-velocity100k-20_20_140` and
`commu-gan-velocity100k-30_20_140`. Dashboard: http://localhost:6011
(remote port 6011; session `commu-gan-velocity100k-tensorboard`).
Both start from seed 42 with fresh GAN weights, 100,000 batches of 64
eight-step windows, and the same frozen prior snapshots. This is 800,000
optimizer updates per network. Old datasets, 20k/50k GANs, priors and Unity
exports are preserved. Human training data and the revised validation/test
partition are unchanged; validation still samples 64 fixed eight-step windows.

The new generator objective is L_adv + 10 L_feature + 10 L_endpoint_velocity.
The new term is the batch-mean Euclidean norm of all nine endpoint-velocity
errors, in rotating torso coordinates and body-reference-lengths/second, after
undoing network standardization. It includes left hand, right hand and head;
vector differences penalize both magnitude and direction. This is our extension
to ACE, not its published feature list. Configuration key:
`proposed_unreported_settings.endpoint_velocity_weight`. Missing key defaults
to zero for legacy compatibility. The old global config remains unchanged;
each experiment has its own explicit weight of 10.

Best checkpoints now minimize validation feature norm plus velocity norm
(equivalent to the weighted non-adversarial objective divided by 10). This is
logged as `validation/selection_objective`; it is not directly comparable with
old best-feature-only scores. Individual tags remain separate:
`train/endpoint_velocity_norm`, `validation/endpoint_velocity_norm`,
`validation/left_hand_velocity_error`, `validation/right_hand_velocity_error`,
`validation/head_velocity_error`, and `validation/feedback_feature_norm`.

Geometry diagnostics compare predicted endpoint/torso positions against FK
from the same predicted joint angles, plus predicted endpoint velocities
against temporal derivatives of FK endpoints. Both unclamped FK and
Unity-equivalent clamped FK are logged under `validation/geometry/`.
There is no geometry-consistency optimization penalty in this experiment.
Orientation consistency is not measured by this FK interface. Position reports
include the shared seed; velocity checks exclude temporal derivative edges.
These remain short-window diagnostics; long-rollout Unity checks are still needed.

The baseline audit across all 18 model/clip/speed combinations is
`outputs/ace_retargeting/prior400k_comparison_20261124T013944Z/resplit50k_20261124T025407Z/geometry_consistency.json`.
Calibration matched 100 saved Unity poses within 2.99e-7 reference lengths for
endpoints. On half-speed Active, unclamped FK wrist-position discrepancy is
0.0118/0.0158 for the 20/20/140 prior GAN, and 0.0232/0.0219 for 30/20/140.
These are inconsistencies within predicted robot states, not human tracking errors.
The server suite retains that report, source snapshots, source hashes, configs,
20 passing tests and per-run GPU train/resume preflight reports.

```bash
python -m unittest discover -s ace_retargeting/tests -v
python -m ace_retargeting.geometry_audit \
  --exports outputs/ace_retargeting/prior400k_comparison_20261124T013944Z/resplit50k_20261124T025407Z/unity_final_pair \
  --output /tmp/geometry_consistency.json
```
