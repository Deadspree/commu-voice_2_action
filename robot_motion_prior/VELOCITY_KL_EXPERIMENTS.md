# Velocity consistency and matched KL experiments

## Current parallel runs — updated 20 November 2026

The duplicate beta 0.2 trainer and its sequential queue were stopped at the user's request. Its interrupted checkpoint is preserved. The original completed run `lab_20261119T114436Z` supplies the beta 0.2 baseline.

The two new 180-epoch runs are active in independent tmux sessions on the same GPU:

| Beta | Session | Run directory under the suite |
| --- | --- | --- |
| 0.05 | `commu-kl-005` | `beta_0p05` |
| 0.01 | `commu-kl-001` | `beta_0p01` |

Suite: `/home/minh/Works/commu-voice_2_action/outputs/robot_motion_prior/kl_ablation_20261120T031904Z`. Attach on the server with `tmux attach -t commu-kl-005` or `tmux attach -t commu-kl-001`. Detach with Ctrl+B, then D. Both runs appear in the existing TensorBoard log directory.

`parallel_manifest.json` records the launch configuration, identical expected initial-weight fingerprint, data identity, generated script hashes, session names and log paths. Generated scripts in `parallel_scripts/` train one variant and then run full-window velocity diagnostics for its best and last checkpoint. Each case writes its own `.exitcode` file when its training and diagnostics finish; 0 means success. The absence of an exit-code file while the pane is alive means the case is still running.

The old `suite.json` is marked `superseded_by_parallel` and its runner refuses to resume that sequential queue. Its run-status entries point to the parallel execution. The three-run launcher described later is historical and should not be used to restart these jobs. Parallel execution changes GPU sharing and wall-clock timing; architecture, seed, prepared data, training schedule and per-run optimizer settings remain the same.


These are diagnostics and controlled experiments for the CommU adaptation. They do not change the published-method default, the existing trainer, network, prepared data, loss definition, or old checkpoints.

## What the velocity diagnostic measures

Run from the repository with its existing Conda environment:

```bash
python -m robot_motion_prior.velocity_diagnostics \
  --checkpoint outputs/robot_motion_prior/lab_20261119T114436Z/checkpoints/last.pt \
  --output outputs/robot_motion_prior/lab_20261119T114436Z/velocity_consistency/epoch180
```

On a different machine, add `--data` with that machine's prepared-data path. A `--windows` value of 0 (the default) evaluates all valid windows. Default: eight predicted steps, validation split, CPU, batch 256. The 50 validation trajectories provide 19,600 overlapping windows; they are not 19,600 independent recordings.

Each window starts at the recorded state. Every subsequent state is predicted feedback. The posterior encoder receives that current predicted state and the recorded next state, and supplies its mean latent. This measures posterior reconstruction, not unconditional generation. No optimizer is used.

The report separates:

| Comparison | Meaning |
| --- | --- |
| `output_vs_recorded` | Predicted velocity channels vs recorded velocities at all eight predicted steps |
| `output_vs_recorded_interior` | The same target error restricted to steps 1–7 for a matched comparison |
| `output_vs_own_derivative` | Predicted velocities vs derivatives of the model's predicted positions/orientations |
| `own_derivative_vs_recorded_velocity` | Velocities implied by predicted geometry vs recorded velocities |
| `recorded_stencil_check` | Recorded velocities vs derivatives recomputed from recorded positions/orientations; expected near zero |

Derivatives use surrounding samples at interior frames only, matching the dataset's central differences. Initial and final window samples are excluded from consistency comparisons to avoid one-sided boundary artifacts. The initial recorded state supplies the preceding sample for predicted step 1.

Torso translation is measured in the base frame. Torso angular velocity is `log(R_after R_before^-1) / elapsed`, expressed in base axes. Head and hand coordinates are differentiated in the rotating torso frame; these are not world velocities rotated into torso axes. Quaternions are normalized for rotation derivatives; invalid pairs are counted and produce null metrics if no valid samples remain, never silent zeros.

Each group and axis gets standardized MSE and original-unit RMSE. Linear units are neutral base-to-head reference lengths per second, not calibrated metres per second. Angular units are radians per second. The diagnostic does not perform forward kinematics: positions inconsistent with joint angles remain a separate Unity geometry check.

Reports include `metrics.json`, exact trajectory/start selections in `windows.json`, and TensorBoard scalars under `velocity_diagnostic/*`. These standalone reports cannot alter training RNG state or checkpoint selection. Velocity diagnostic scalars are produced when the diagnostic runs, not every training epoch.

## Historical three-run sequential launcher

```bash
bash robot_motion_prior/scripts/start_kl_experiments.sh
tmux attach -t commu-kl-ablation
```

The launcher creates a new timestamped `outputs/robot_motion_prior/kl_ablation_*` suite, leaving the original `commu-motion-prior` session and its checkpoints intact. It runs beta 0.2, 0.05, and 0.01 sequentially on the lab GPU. Beta 0.2 is the baseline; 0.05 and 0.01 are experimental choices, not claimed ACE settings.

All runs use the same seed 42, expected initial model weights, prepared-data identity, batch size, shuffle protocol, architecture (latent 32, 8 experts, width 512), normalization, MSE/KL reductions, per-transition Adam updates, clipping, and 180-epoch LR schedule. Teacher forcing lasts 20 epochs, scheduled sampling 20, and autoregressive training 140. No KL warmup, new loss term, state projection, changed velocity weights, or consistency penalty is added.

`suite.json` stores status, exact configs, original source hashes, data identity, and expected initial-weight fingerprint. The runner verifies that only `training.kl_beta` differs. Each run has separate checkpoints, console log, and ordinary training TensorBoard events. The untouched trainer still selects best checkpoints using its fixed 1,024-window validation sequence MSE.

After each run finishes, the runner evaluates both `best.pt` and `last.pt` with the consistency diagnostic across all validation windows, storing results in that run's `velocity_diagnostics/best` and `velocity_diagnostics/last` directories. This all-window report differs from the trainer's 1,024-window checkpoint-selection metric; never compare the two as identical scores. Best checkpoints may come from earlier curriculum phases; compare checkpoint epochs as well as scores. `suite.json` contains the final diagnostic summaries.

Use the existing TensorBoard log directory, `outputs/robot_motion_prior`, to see all three runs. The suite is a single-seed screening experiment, not evidence that a beta value wins across all seeds. Reduced beta may improve reconstruction while harming Gaussian-prior generation; no conclusion about latent controllability follows from velocity MSE alone.

To resume after a failure, first confirm the old suite process has ended and clear only its finished tmux session. Then run:

```bash
bash robot_motion_prior/scripts/start_kl_experiments.sh --resume-suite /absolute/path/to/kl_ablation_suite
```

Completed variants are skipped. A partially trained variant resumes from its last completed-epoch checkpoint; it does not claim exact mid-epoch continuation. A process lock prevents two runners operating the same suite. Changed experiment sources/configs or data identities are rejected.
