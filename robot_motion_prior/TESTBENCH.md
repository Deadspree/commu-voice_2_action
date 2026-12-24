# Decoder-only Unity motion-prior testbench

This tests the existing **beta=0.01, epoch 63 `best.pt`**, without retraining or
changing the prior architecture, normalization, dataset, or 40D state definition.
It is separate from posterior reconstruction comparisons.

## Open the prepared testbench

1. Open the existing Unity project at
   `/Users/lequangminh/Documents/Works/commu-voice_2_action/simulation/unity/commu`.
2. Use the **top menu bar**, **CommU → Motion Prior → Open prior testbench**.
   This is not the Assets menu or a folder context menu. Save your current scene
   when Unity offers to; the testbench uses its own scene.
3. Press Unity's **Play** button. The suite loads automatically. Then click the
   testbench's **Play** button in the Game view. Make the Game view reasonably
   wide (about 1200 pixels or more) to read all statistics.

The prepared suite is at:

```
outputs/robot_motion_prior/kl_ablation_20261120T031904Z/beta_0p01/testbench_v1/testbench.json
```

The scene stores this repository-relative path. If loading fails, paste the full
path into its Load field. No Python process, server connection, webcam, or robot
hardware is needed for playback. The original tracking/collection/evaluation
scenes remain separate.

To load another suite, stop Play mode, select **Motion prior testbench** in the
Hierarchy, set **Suite Path** in its Inspector, then enter Play mode again. A wide
16:9 Game view makes the three robots and controls easiest to inspect. Turn off
the Game view's **Gizmos** toggle for an uncluttered view; the actual FK trails
still render.

## What to inspect

| Tab | Left robot A | Centre robot | Right robot B |
| --- | --- | --- | --- |
| Motion coverage | Selected latent pattern | Static starting pose | Another latent pattern, same starting state |
| Latent control / joint goals | Short-horizon latent-search controller | Static requested goal | Zero or random latent baseline |
| Stability (20 s) | Selected latent pattern | Static starting pose | Another latent pattern, same starting state |

Coverage and stability reuse the same 50 generated clips: ten diverse validation
starting states, each with five latent patterns, **600 predictions / 601 states /
20 seconds at 30 Hz**. Use Next/Previous to inspect all ten, rather than judging
one starting pose. The patterns are zero, one constant Gaussian code, smoothly
varying Gaussian codes (AR(1), 0.5-second correlation time), independent Gaussian
codes each step, and a second independent random seed. Gaussian samples are
32D N(0,I). Constant/smooth/random use the same first code within an initial-state
group; random2 has its own seed. These are probes, not labels of learned skills.

The control tab contains five explicit joint-angle goals, each with search, zero,
and random baselines (150 predictions / 5 seconds). The shared starting pose is
the most neutral of the selected recorded poses, with velocity channels zeroed
to represent rest. Search evaluates 64 candidate latent sequences over four
predicted steps, applies the first code, then replans. Candidates include zero
and the previous code; the others come from N(0,I). Cost measures normalized
joint-goal error, a small penalty for changing other joints, raw limit violations,
and latent magnitude. This is an engineering probe, not an ACE-trained policy
or the future GAN. Failure with this search budget does not prove a goal is
unreachable. Goal angles obey configured limits; self-collision is not validated.

Play/Pause, Restart, scrubbing and view speed are shared by A/B. View speed only
changes playback timing. Cyan/purple/gold trails show the actual applied rig's
left hand/right hand/head paths, including torso motion relative to the fixed
base. The centre robot is a static reference, not a recorded future sequence.

Enable **Joint / stability details** to see nine joint ranges, reference-bin
coverage, peak applied speeds, paired differences from zero codes, and velocity/
geometry consistency. It is a draggable window. Numbers describe the **whole
clip**, not just playback up to the current cursor.

## Measurement definitions and limitations

- **No future-state input:** generation calls only `model.prior(previous, z)`.
  All 40 raw predicted state channels feed back unchanged. No encoder, future
  recordings, resetting, joint clamping, quaternion repair or FK projection is
  used in the generation loop. Initial states come from validation recordings;
  training recordings supply coverage reference distributions only.
- **Raw versus display:** Unity's existing controller clamps angles for display.
  Raw limit counts/max overshoot are computed before that clamp. Applied speed
  checks use the resulting clamped angles; raw speed checks are saved separately.
  A nonfinite prediction terminates a clip and records the failure; the viewer
  holds its last valid pose for the remaining requested duration and shows the
  termination reason. Holding is not exported as extra generated frames.
- **Joint coverage:** 20 bins per configured joint range, fraction of occupied
  training bins visited by the probe. A frame counts only when all nine raw
  angles are valid (1e-4 degree tolerance). This measures marginal ranges, not
  coordinated skill diversity. See `joint_metrics.csv` for all joints/cases.
- **Workspace coverage:** actual Unity FK, in the rotating torso coordinate
  system, divided by the neutral base-to-head length. Each endpoint uses a
  6×6×6 grid bounded by its training-data range. Coverage is the fraction of
  occupied training cells visited by valid raw-angle frames. Out-of-bounds points
  are counted separately, never folded into edge cells. The aggregate report
  unions free-generation clips only, excluding goal-controller clips.
- **Latent effect:** mean raw joint-angle difference from the matching zero-code
  feedback rollout, excluding the shared initial state. Influence alone is not
  goal control. Goal error is MAE over the explicitly selected joint(s), in degrees.
  A raw goal hit requires error ≤2 degrees for 0.5 seconds and all raw joint angles
  valid throughout that interval. These are our engineering thresholds, not
  published ACE acceptance criteria. Applied final/best errors are also saved.
- **Stability:** inspect all 20 seconds, raw violations, applied speed limits,
  stillness and geometry consistency. `stability_metrics.csv` reports per-second
  speed RMS/max, raw limit fraction, displacement and stillness (<1 degree/s in
  every joint). Speed caps (45/90/30 degrees/s for torso/arms/head) come from our
  collector, not verified hardware specifications; tolerance is 0.05 degree/s.
- **Consistency:** Unity compares predicted keypoints/quaternion with actual
  applied FK and predicted velocity channels with central derivatives of that
  geometry (interior frames only). Python also reports velocity channels versus
  derivatives of the raw predicted state itself. Linear quantities use reference
  lengths or reference lengths/s; angular velocities use rad/s. These two
  consistency checks answer different questions. They are not reconstruction
  errors against recorded futures. A still robot can be stable but have poor
  coverage; large motion alone does not establish controllability.
- **Unavailable:** automated self-collision, motor torque/dynamics and physical
  hardware safety validation. Inspect collisions manually; this is a kinematic
  Unity testbench, not a hardware deployment tool.

## Reports and TensorBoard

Click **Measure all / save report** to recompute all rig measurements. This writes
`unity_suite_metrics.json` next to `testbench.json`. It yields between clips and
restores the selected playback pose afterwards. A report was already generated
and checked in an isolated Unity instance for the prepared suite.

The same folder also contains `probe_metrics.json`, `joint_metrics.csv`,
`stability_metrics.csv`, per-case clip JSON, and `tensorboard/`.

```bash
cd /Users/lequangminh/Documents/Works/commu-voice_2_action
conda activate commu-voice-2-action
tensorboard --logdir outputs/robot_motion_prior/kl_ablation_20261120T031904Z/beta_0p01/testbench_v1/tensorboard
```

TensorBoard's `probes/<case>/<metric>` values are standalone test results at step
zero, not additional training epochs. Unity FK measurements are in its JSON
report. Changing view selections does not regenerate or optimize motion.

## Reproduce a new suite

Use a **new output folder**; existing suites are deliberately protected from
accidental overwrite. Default seed is 20261123. No new dependencies are required.

```bash
python -m robot_motion_prior.testbench \
  --checkpoint outputs/robot_motion_prior/kl_ablation_20261120T031904Z/beta_0p01/checkpoints/best.pt \
  --data dataset/robot_motion_prior/processed/pilot \
  --output outputs/robot_motion_prior/kl_ablation_20261120T031904Z/beta_0p01/testbench_v2
python -m unittest robot_motion_prior.tests.test_testbench -v
```

Optional flags: `--initials`, `--seconds`, `--control-seconds`, `--seed`. Default
durations are the requested 20-second generation and five-second goal trials.
The source checkpoint SHA-256 and dataset identity are saved in the suite; data
identity must match the checkpoint. Prepared data under `pilot` actually contains
the full 200,000-frame collection, despite the historical folder name.

The prepared checkpoint SHA-256 is
`66cc4f87d7f7dce0d70281ba403f0f3a06f14c95ddef91111f676c525bd8dca8`.

Next: review several starts, all goals and the exported violations before deciding
whether to proceed to a GAN or change prior/data training. Broad aggregate
coverage does not override poor goal control or raw-state instability.
