# Motion-prior validation audit — 20 November 2026

## Conclusion

No indexing, normalization, target-selection, or MSE-reduction defect was found
that explains the plateau. The controlled results show a real generalization
failure, concentrated in velocity prediction. There is also a reporting confound:
the online training loss and frozen-model validation loss are not identical
experiments. That confound exists in the reference trainer too, and does not
explain the large gap observed here.

The running job, source files on the server, optimizer settings and saved model
checkpoints were left unchanged. Diagnostics used independent CPU model copies;
no diagnostic updates were saved back to a training checkpoint.

## Controlled comparison

Run: `/home/minh/Works/commu-voice_2_action/outputs/robot_motion_prior/lab_20261119T114436Z`.
Compared the epoch-25 best checkpoint and an epoch-143 snapshot of `last.pt`.
For each split, selected 128 valid nine-state windows with NumPy seed 2026,
batched in groups of 64. All tests predicted eight steps and fed predictions back.
Both encoder and decoder received the same condition. Mean-posterior tests used
recorded next states only to infer the posterior, exactly as the existing evaluator.
These are posterior reconstruction tests, not unconditional generation tests.

| Frozen checkpoint | Training-window MSE | Validation-window MSE |
| --- | ---: | ---: |
| Epoch 25 | 0.00300615 | 0.01447726 |
| Epoch 143 | 0.00090249 | 0.02814810 |

These are identical protocols on different splits: fixed weights throughout each
window, posterior means, and the same normalization and channel weights. At epoch
143 validation error is **31.19 times** training error. Frozen training error
improved after epoch 25 while frozen validation error deteriorated. The falling
online training curve is not translating to held-out performance.

## Training/evaluation differences checked

Training updates Adam after every transition; evaluation keeps the weights fixed.
This is visible in `sequence_training.py`, and follows the author trainer at
[the inspected commit](https://github.com/electronicarts/character-motion-vaes/blob/3417d5b7a897d0cb222218d3bb320e76e8119274/vae_motion/train_mvae.py).
The online training number can therefore be optimistic relative to inference.

Each adaptive diagnostic restored the checkpoint weights and a deep copy of its
saved Adam state before each 64-window batch. Validation-target updates below
were performed only on throwaway diagnostic copies; those values are not valid
held-out validation scores and must not be used for checkpoint selection.

| Epoch-143 diagnostic | Training-window MSE | Validation-window MSE |
| --- | ---: | ---: |
| Frozen weights, posterior mean | 0.00090249 | 0.02814810 |
| Frozen weights, posterior samples | 0.00093938 | 0.02812113 |
| Training routine, Adam LR set to zero | 0.00093938 | 0.02812113 |
| Training routine, saved Adam LR | 0.00080383 | 0.02470922 |

The zero-LR training routine exactly matched the independently calculated frozen,
sampled predictions. Mean versus sampled latents barely changed validation error.
Enabling updates reduced error, but could not explain a roughly 31x split gap.
An independent MSE calculation also matched `evaluate_sequences` to approximately
1e-9 absolute error on the inspected batches. The evaluator is not simply reporting
an inflated or incorrectly reduced number.

## Which features fail

At epoch 143 on the sampled validation windows, **88.72% of total standardized
squared error came from velocity channels**, weighted by their channel counts:

| Feature group | Mean error over that group's standardized channels |
| --- | ---: |
| Joint angles | 0.00578840 |
| Torso position | 0.00389463 |
| Torso orientation | 0.00412838 |
| Torso linear velocity | 0.04519839 |
| Torso angular velocity | 0.04388307 |
| Endpoint positions | 0.00519347 |
| Endpoint velocities | 0.08129394 |

Validation MSE increased from **0.00205371 at the first predicted step** to
**0.06142083 at the eighth**. The state transition errors compound in feedback;
this is not solely a plotting effect or a large joint-angle error in one frame.
Group errors are in standardized coordinates, not degrees or metres.

## Dataset and source checks

- The six inspected training, dataset, model and evaluation files on the server
  matched the checksummed transfer snapshot.
- The loaded checkpoint and dataset identities matched.
- There are 400 training trajectories (160,000 states) and 50 validation
  trajectories (20,000 states), with disjoint trajectory files and bounded windows.
- Dataset normalization exactly matched checkpoint normalization.
- Independently refitting the normalizer using training states reproduced its
  means and standard deviations exactly.
- Validation standardized feature stds averaged 1.0056 (largest channel 1.0830),
  rather than showing a gross scale mismatch against the training split.
- Recomputed position derivatives agreed with saved endpoint and torso linear
  velocities within 1.75e-6 in the prepared state's units. No one-frame velocity
  shift was found in that check.
- Inspection found no off-by-one in `[initial, next_1, ..., next_8]` windows,
  trajectory wrapping, differing MSE definitions, or accidental decoder-condition
  mismatch between the encoder and decoder.

## Full predicted-feedback latent ablation

A separate epoch-152 snapshot was used for this test. It is distinct from the
checkpoint used in the earlier comparison. All modes started from the same recorded
initial state and then used their own predictions as the following input.

For `encoded_mean`, the encoder used the current predicted condition and recorded
next state. The `zero` and `random_prior` modes did not use the recorded next state
to construct their latent. There were 128 validation windows for the eight-step
case, and four fixed validation trajectories for the five-second case.

| Test | Encoded mean | Zero latent | Random Gaussian latent |
| --- | ---: | ---: | ---: |
| Eight-step MSE | 0.02895683 | 0.02895149 | 0.02896793 |
| Five-second joint MAE | 17.7814 degrees | 17.8005 degrees | 17.9681 degrees |

Replacing the encoded mean with zero changed the **predicted sequence's** joints
by 0.000746 degrees on average over eight steps, and 0.13294 degrees over five
seconds. This provides sequence-level evidence of weak useful posterior encoding;
it does not prove the decoder is insensitive to every possible latent control.
It is stronger and more specifically scoped than the earlier single-step ablation.

## What is established, and what is still a hypothesis

Established: a real held-out generalization gap, accumulating feedback error,
velocity-dominated error, and weak useful posterior encoding in the tested windows.
The tested arithmetic/data handling does not explain the plateau.

Likely interpretation: the network is fitting the specific training trajectories
without learning transitions that transfer well to unseen trajectories. A strong
previous-state predictor and a nearly uninformative posterior can coexist with
low training reconstruction error. The contribution of decoder capacity, KL
pressure and motion coverage has not been isolated by these checks; it would be
incorrect to declare a particular hyperparameter the proven cause.

Recommended next steps are to log a frozen-weight training-window score alongside
the identically defined validation score, then run a short, controlled KL/posterior
ablation using the same architecture, data, seeds and evaluation windows. Compare
both reconstructed states and sequence-level latent usefulness before another full
run. Preserve epoch 25 as a baseline rather than replacing it with the latest
checkpoint solely because that checkpoint trained longer. Changing optimizer
update timing would be a method change, not a demonstrated correction to an
incorrect port of the referenced trainer.
