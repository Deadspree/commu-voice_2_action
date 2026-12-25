# Upright source-posture offset

In **CommU → EMAGE → Open Sentence to Motion**, the **Upright posture** option
is enabled by default for new generation requests. Select **Generate & Play**
to apply the chosen setting. This option corrects source SMPL-X motion before
both the human skeleton preview and CommU IK, keeping their geometry consistent.
It works with Arms only and with either facial-motion setting.

**Upright demo** and **Original demo** play the same saved greeting with and
without correction. Their audio, timing and original EMAGE motion are identical.
Existing saved jobs retain their original clips; changing the checkbox affects
new generation, not an already loaded clip. The original **Load example** button
continues to load the previous example.

## Method

`emage_face_test/config/posture_offsets.json` contains three constant 3D rotation matrices, fitted once
from the saved neutral-speaking greeting
`outputs/emage_sentence/20261221T145317612Z_1f6a67da/motion.npz`:

- **Spine1 (3):** align the average Spine1-to-neck span with pelvis-local up.
- **Neck (12):** align the average neck-to-head span with pelvis-local up after
  torso correction.
- **Head (15):** level the average head-frame pitch/roll while retaining the
  original average heading.

Each corrected local rotation is `R_corrected(t) = Q_offset @ R_original(t)`.
The same Q is used at every frame and for every new clip. Calibration is not
re-estimated from each input sentence, and each frame is not forced upright.
Relative rotations between frames of each corrected joint are preserved.
The greeting is a practical baseline; other clips can still contain intentional
leans and head tilts.

Pelvis rotation/translation, bone lengths, all other local joint rotations,
expressions and timing remain unchanged. Shoulder-relative arm targets are
unchanged because the torso correction rotates the upstream Spine1 and its
whole subtree together. The corrected head joint frame is retained for future
mesh/orientation use; the current head IK still matches its neck-to-head point
vector. No IK, joint limits, speed limits, model weights or motion-prior/GAN
training are changed.

The matrices use **SMPL-X source axes**, before conversion to the common robot
axes. The profile's `axisAngleDegrees` entries describe the matrices as rotation
vectors; they are not independent Euler angles to subtract. The runtime verifies
that the calibration's SMPL-X model hash matches the approved body model.

## Saved data and provenance

- `motion.npz`: unmodified raw EMAGE output.
- `motion_upright.npz`: corrected source motion, present only when enabled.
- `body_worker.npz` / `robot_clip.json`: skeleton and robot motion derived from
  the selected source motion.
- `body_worker_result.json` / `result.json`: enabled flag, fixed offsets,
  calibration source/hash and profile hash.
- `result.json.mocapFile`: raw motion path, retained for compatibility.
- `result.json.processedMocapFile`: source motion used by FK and retargeting.

Reproducibility: `python -m emage_face_test.posture_offset --calibrate-motion <motion.npz> --output
<new-profile.json>` creates a separate calibration profile without overwriting
an existing profile. Runtime currently uses the checked-in default profile;
creating a new file alone does not select it.

Validation artifacts are in
`outputs/emage_sentence/upright_validation_20261222/`. Unit checks cover upright
calibration, preserved per-joint temporal rotations and shoulder-relative arm
targets, unchanged other joints, opt-out behavior and invalid input rejection.
