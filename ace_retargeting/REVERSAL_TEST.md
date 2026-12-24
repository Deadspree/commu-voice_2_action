# Active clip: GAN versus frozen-prior latent search

This is an offline capacity diagnostic, not a new training run. GAN `last.pt`
(update 20,000) and the beta=0.01 prior are unchanged. Both outputs use the same
frozen prior, full 40D raw predicted feedback and identical pre-switch states.

## Open in Unity

1. Stop Play mode in the existing Unity project.
2. Top menu: **CommU -> ACE -> Open Active reversal test**.
3. Press Unity **Play**, then **Play inside the Game view**.

Default: **Speed + collector acceleration envelope**, **Left / motion**, 0.5x
playback speed. Each excerpt is 1.5 seconds at 30 Hz. The detected switch is at
0.33 seconds in the excerpt; the first 0.3 seconds are the same GAN prefix.
Click Restart then Play to replay. Switching cases/modes resets playback.

| Location | Content |
| --- | --- |
| Left | Active BEAT2 human skeleton; selected wrist highlighted yellow |
| Middle | Original GAN last.pt rollout |
| Right | Same frozen prior driven by optimized latent codes |

Green rings show the selected hand's target in each robot's rotating torso
frame. The green line connects actual hand to target. Targets can be outside
robot reach. Use the **View** slider to inspect depth from different angles.
A wide 16:9 Game view is recommended; turn off Game-view Gizmos if legacy labels
clutter the view. No server connection or Python process is needed to play.

## Cases and controls

- **Left / motion**, **Right / motion**: desired *change* in human hand position,
  anchored to the robot hand immediately before the switch. This removes the
  pre-existing absolute-position mismatch. Start with these cases.
- **Left / absolute**, **Right / absolute**: directly track the human's normalized
  hand position. These also include pre-existing pose/size mismatch, so reducing
  absolute error can conflict with immediately following a turn.

Both controls and all search methods use the same windows:

| Hand | Turn in original Active clip | Turn angle | Original BEAT2 source time |
| --- | --- | --- | --- |
| Left | 2.70 s | 121 deg | 27.70 s |
| Right | 7.33 s | 166 deg | 32.33 s |

These are the strongest eligible direction changes per hand, using only the
human trajectory plus initial-state validity/alignment checks. Starting robot
angles/speeds are valid, its hand is moving broadly in the human's old direction,
and conservative braking distance fits the selected acceleration envelope.
The whole excerpt comes from `1_wayne_0_111_111`, the original Active test clip.

The first mode, **Speed limits only**, enforces joint ranges and the collector's
45/90/30 deg/s caps (torso/arms/head). Accelerations are displayed but unchecked.
It can produce abrupt movement. The second mode additionally checks a
**collector-derived acceleration envelope**: 3.5 * speed cap / minimum duration.
For our one-second minimum duration this is 157.5/315/105 deg/s^2. The factor 3.5
includes margin above minimum-jerk's theoretical ratio of approximately 3.079.
These are diagnostic collection settings, **not verified hardware limits**.

All final search solutions passed their mode's joint/speed/acceleration checks.
The GAN itself can violate those checks; violations are displayed, not hidden.
Raw joint limits use 1e-4 deg tolerance, speed 0.05 deg/s, acceleration 1 deg/s^2.

## How the search works

- Identical original GAN states are retained until the switch. Search cannot
  pre-brake before it. Both branches then feed back raw model states, without
  angle clamping, quaternion repair, FK projection or recorded-state injection.
- Search optimizes 36 future 32D codes from six initializations: original GAN
  codes, zero, unit Gaussian and perturbed variants. Adam uses LR 0.08, 160
  iterations; cases without a feasible candidate receive up to 200 extra
  iterations emphasizing constraints. The latent bound contains the GAN's
  observed codes; it is saved per case.
- Cost uses actual robot FK hand-position and velocity errors, a directional
  response term, joint/speed (optionally acceleration) penalties, small latent
  magnitude/pose-drift terms and predicted-keypoint/FK consistency.
- Feasible candidates with sustained movement in the new direction within the
  first ten steps rank ahead of candidates without such a response. This does
  not guarantee a solution is found. The model weights are never optimized.
- **Search knows the post-switch human trajectory.** It is an offline oracle,
  not a fair online GAN replacement or proof that a causal controller should
  match all its timing. It has no control of the shared pre-switch prefix.
- An independent direct joint-space optimizer supplies a reference. It bypasses
  the prior and obeys the same constraints. Its best found error is shown above
  the human skeleton; it is not a proof of the global optimum. Its remaining
  error exposes reachability/speed/proportion limitations in the target task.

Differentiable FK uses the actual Unity hierarchy, scales, marker offsets and
controller Euler convention (Ry Rx Rz). It was validated against 100 Unity poses:
maximum endpoint discrepancy <3e-7 reference lengths. Autograd was also checked
against finite differences. Final search paths were replayed and independently
measured in Unity, including raw constraint counts.

## What the numbers mean

Values summarize the **36 post-switch predictions**, not playback up to the
cursor. Position errors are reference lengths; velocity errors reference lengths/s.
Each character uses its own agreed body-length normalization.

- Target error/velocity error: actual applied robot hand versus selected target.
- Limits/speed/accel violations: raw angle trajectory before display clamping.
- Peak acceleration includes the transition from the shared prefix.
- Response: start of the first three consecutive positive projected-velocity
  steps in the requested new direction. Threshold is max(0.02 reference lengths/s,
  10% of the initial target speed). **Not detected** means none was found in the
  1.2-second post-switch interval, not that the robot was completely stationary.
- Low average position error alone does not establish a prompt reversal.

Default strict-mode movement-only results:

| Hand | GAN position error | Latent search | Direct joint reference | GAN response | Search response |
| --- | ---: | ---: | ---: | --- | --- |
| Left | 0.114 | 0.054 | 0.038 | 0.57 s | 0.07 s |
| Right | 0.345 | 0.191 | 0.154 | Not detected | Not detected |

The direct joint reference responds in approximately 0.13 s for the strict right
case. Speed-only search responds in approximately 0.03 s for both hands, but
its acceleration can be much higher. Thus the left case demonstrates useful
prior capacity that the GAN does not select. The sharp right case remains a
possible prior/search limitation under smoother constraints. The common starting
state comes from the GAN rollout and can contain predicted-state/FK inconsistencies
even when its joint angles and speeds are valid; both branches retain these same
values. A failure can therefore reflect off-manifold conditioning as well.
Search failure is
not proof of unreachable latent motion. The nonzero joint-reference errors also
show that exact copying of the human trajectory is not generally achievable.

These results support a mixed diagnosis; they do not justify blaming only the
GAN or declaring the motion prior universally adequate. Only two selected turns
and these finite search budgets were tested. No torque, self-collision, jerk or
physical hardware validation is included.

## Artifacts and reproduction

Under `outputs/ace_retargeting/gan_20261123T061338Z/`:

- `reversal_v4/`: speed-only checks.
- `reversal_v5/`: speed plus collector acceleration (default).
- Each contains `comparison_suite.json`, four `clip_N.json`, `search_results.json`,
  `search_N.npz` (optimized codes and direct-joint reference angles), and
  `clip_N_unity_metrics.json/csv` after Unity measurement.
- Earlier exploratory `reversal_v1` through `v3` remain on the lab server for audit;
  they are not the default viewer exports.

The suite stores GAN/prior/source hashes, selected states and event timing.
The search-code hash covers the archived NPZ plans. **Measure all clips / save
reports** recomputes native geometry metrics, then restores the selected playback.

On the lab server, from `/home/minh/Works/commu-voice_2_action`, use a fresh output
folder and the existing Conda environment:

```bash
python -m ace_retargeting.reversal \
  --run outputs/ace_retargeting/gan_20261123T061338Z \
  --active outputs/ace_retargeting/gan_20261123T061338Z/human_comparison_v1 \
  --calibration ace_retargeting/configs/commu_fk.json \
  --output outputs/ace_retargeting/gan_20261123T061338Z/reversal_new \
  --collector-acceleration
python -m unittest discover -s ace_retargeting/tests -v
```

Omit `--collector-acceleration` for speed-only checks; event selection still uses
identical valid/stoppable initial-state criteria. Both modes therefore use the
same turns and pre-switch states. `--iterations` controls the base search budget.
No additional dependencies were introduced. The existing human comparison,
prior testbench, tracking and collection scenes are preserved.
