# Lab-server Motion VAE training

Server: `minh@10.0.1.204` through `lab-jump` (`a6000-23`, RTX A6000 48 GB).
Remote project: `/home/minh/Works/commu-voice_2_action`.
Conda prefix: `/home/minh/miniforge3`, environment: `commu-voice-2-action` (Python 3.11).
Credentials are entered interactively; none are saved in repository files.

The lab snapshot contains the current V2 motion-prior code and the prepared
200,000-frame dataset, including the original split, normalizer and state schema.
The directory remains named `pilot`; its name does not describe its size.
`lab_transfer_manifest.json` records source-file and dataset SHA256 checksums,
local Git revision and prepared dataset identity. No Unity assets or old model
weights are needed for this training job.

## Connect and activate

From the Mac:

```bash
ssh -J lab-jump minh@10.0.1.204
```

On the server:

```bash
source /home/minh/miniforge3/etc/profile.d/conda.sh
conda activate commu-voice-2-action
cd /home/minh/Works/commu-voice_2_action
```

Install only the motion-prior dependencies when recreating this environment:

```bash
python -m pip install -r robot_motion_prior/requirements-gpu.txt
```

The CUDA wheel is `torch==2.11.0+cu128`, matching the repository's existing pin.
Torchvision, MediaPipe, Unity and rendering dependencies are unnecessary here.
Installed package versions are captured in `lab_environment.freeze.txt`.

## Verify before training

```bash
python -m robot_motion_prior.scripts.lab_preflight
```

This verifies all transferred-file hashes, performs a real CUDA operation, checks
the data, runs the unit tests, and executes a capped three-epoch check covering
teacher, scheduled and autoregressive phases with the full 512-unit architecture.
Its outputs are labelled `lab_preflight_*`; they are not accepted trained models.
The final report is `outputs/robot_motion_prior/lab_preflight_report.json`.

## Start the full training job

```bash
bash robot_motion_prior/scripts/start_lab_training.sh
```

The launcher creates a fresh run, writes a console log, and starts session
`commu-motion-prior` in tmux so disconnecting SSH does not stop training.
The full config is `robot_motion_prior/configs/lab_server.yaml`: CUDA required,
no training-batch cap, all 200,000 source frames, batch size 64, eight-step windows,
20 teacher + 20 scheduled + 140 autoregressive epochs, and a 180-epoch LR decay.
The architecture, state and losses match the local V2 implementation.
There are 19,600 optimizer updates per full epoch; each new epoch does more work
than the former one-step trainer. Watch the measured progress rather than assuming
it has the old epoch duration.

```bash
tmux attach -t commu-motion-prior
```

Detach with **Ctrl+B**, then **D**. Ctrl+C stops the training process and saves an
interrupted checkpoint. Completed-epoch continuation should use `last.pt`:

```bash
bash robot_motion_prior/scripts/start_lab_training.sh --resume /absolute/run/checkpoints/last.pt
```

The launcher refuses to replace an existing tmux session. For another simultaneous
or later run, set a distinct name, such as
`COMMU_TMUX_SESSION=commu-motion-prior-2 bash robot_motion_prior/scripts/start_lab_training.sh`.
A finished pane remains available to inspect its exit code. Logs survive the pane.

## TensorBoard from the Mac

On the server, in a separate terminal with the environment activated:

```bash
python -m tensorboard.main --logdir outputs/robot_motion_prior --host 127.0.0.1 --port 6006
```

On the Mac, forward the server port through the jump host:

```bash
ssh -J lab-jump -N -L 6006:127.0.0.1:6006 minh@10.0.1.204
```

Open `http://localhost:6006`. If that local port is already used, forward local
6007 to remote 6006 and open `http://localhost:6007` instead.
Watch feedback validation MSE, teacher probability, physical errors, and both
labelled rollout diagnostics; low one-step loss alone does not establish stability.


## Extended 400,000-frame run (23 November 2026)

Started `commu-prior-400k-001` using `/home/minh/Works/commu-voice_2_action/outputs/robot_motion_prior/extended400k_beta001_20261123T085854Z`. It trains from scratch with the
previous beta=0.01 run's exact config except its dataset path, and unchanged
trainer/model source hashes. Seed 42, batch 64, 8-step windows and the full
180-epoch curriculum are retained. Dataset normalization is recomputed from
combined training data. Each epoch has 315,056 windows, 4,922 complete batches
and 39,376 optimizer updates. Thus equal epochs entail more updates than before.

Original prepared trajectory bytes and split membership were verified against
the old run. Old data and checkpoints stay intact. New checkpoint selection uses
a mixed original/reversal validation set; directly compare both models on the
same original held-out windows, not only their respective validation curves.
The new run's sibling `.provenance.json` records config, data and source checks.
TensorBoard logs are in its `tensorboard/` directory under the existing log root.

```bash
tmux attach -t commu-prior-400k-001
```


### Parallel 30/20/140 comparison

Session `commu-prior-400k-30-20-140` trains from scratch in `/home/minh/Works/commu-voice_2_action/outputs/robot_motion_prior/extended400k_beta001_30_20_140_20261123T090909Z`. It uses
the same combined dataset, beta 0.01, seed, architecture and optimizer as the
20/20/140 run. Only teacher epochs (30), total epochs (190), and linear LR
decay horizon (190) differ. Both runs continue independently, with separate
checkpoints and TensorBoard events. Because the LR horizon also changes, this
compares complete schedules rather than isolating teacher-forcing duration at
an identical update-wise learning rate. Provenance is in the run's sibling
`.provenance.json`. Both are visible at http://localhost:6008 while tunneled.

## Separate 32-step run (7 December 2026)

Session: `commu-prior32-beta001`. TensorBoard: `commu-prior32-tensorboard`.
Suite: `/home/minh/Works/commu-voice_2_action/outputs/robot_motion_prior/prior32_beta001_20261207T082820Z`.
The new training output is `run/` inside that suite. Its immutable source snapshot
is under `source/`; the shared server trainer and old training folders are not
modified. Local launch provenance is `dataset/robot_motion_prior/32step_lab_launch.json`.

The full run starts from scratch: 400k data, beta 0.01, batch 64, 180 epochs
(20 teacher / 20 scheduled / 140 autoregressive), with 32-step training windows.
Other baseline model/optimizer settings are unchanged. Each epoch has 299,024
valid windows, 4,672 complete batches and 149,504 per-step optimizer updates.
The 32-step validation score is not directly comparable with an eight-step score.
Use the fixed five-second degree diagnostics for common-horizon comparison.

TensorBoard is available at <http://localhost:6012/> while SSH forwarding is up.
To reconnect after closing the laptop:

```bash
ssh -J lab-jump -N -L 6012:127.0.0.1:6012 minh@10.0.1.204
```

The dashboard has `new_32step`, plus static `old8_20best` and `old8_30best`
reference evaluations of the untouched old best checkpoints on the same 1,024
five-second windows. The new run logs long-rollout metrics at initialization
and every completed epoch. Epoch-zero values describe the untrained model.
Per-joint degree errors at one through five seconds, median/p95 errors and
numerical-failure counts are under `validation/rollout_5s/`. Five-second errors
use the recorded next state in the encoder and raw predicted full-state feedback.

Old best/last checkpoint hashes were verified unchanged after launch. A capped
three-epoch CUDA smoke run covered teacher/scheduled/autoregressive phases and
verified TensorBoard tags before the full job started. Smoke outputs are separate
and are not included in the dashboard.
