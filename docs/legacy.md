# Earlier research systems

The active project now focuses on EMAGE/Audio2Face-to-CommU generation and
MediaPipe tracking. The following source projects and their dedicated Unity
scenes, editor menus and controllers were removed:

- `ace_retargeting`: ACE GAN training, latent-search experiments and comparisons.
- `pose_estimation`: DINOv3 image/video-to-joint-angle training and inference.
- `robot_conversation`: Gemini Live plus the older speech-to-motion backend.
- `robot_motion_prior`: motion VAE collection/training, evaluation and testbench.
- `video_generation`: earlier video-generation and pose-comparison workflows.
- `speech_to_motion`: HuBERT/Transformer direct joint-angle training and inference.
- `runpod`: older deployment and TensorBoard tunnel helpers.

## Recover the source

Commit `a2c16c76b9b931fd663e5f1f472dedf5fcad89a7` (`before clean`) contains the
pre-cleanup tracked source and Unity scenes. Open it in another working folder
without changing the active project:

```sh
git worktree add /Users/lequangminh/Documents/Works/commu-research-archive a2c16c76b9b931fd663e5f1f472dedf5fcad89a7
```

Tracked source can be recovered from that commit. Git does not contain ignored
weights, generated datasets or experiment outputs.

## Recover model assets

Archived local model weights and their configurations are grouped under:

```text
/Users/lequangminh/Works/Lab/model_weights/
```

The `commu-voice_2_action_weights_*.json` manifest records original repository
relative paths, archived paths, byte sizes and SHA-256 checksums. Restore files
under their original relative paths inside the recovered worktree and verify
the checksums before loading them. The archives remain unchanged by cleanup.
Datasets and generated experiment outputs were not deleted from the active
repository's local storage; these ignored artifacts need separate preservation.

## Current shared components

The current sentence scene keeps the shared `DirectIkComparison`, `MotionPriorRig`
and point shader under `Assets/CommU/SpeechMotion/src/`, along with
`EmageSentencePlayer` and its Editor setup. Their script GUIDs and robot geometry
are preserved. The legacy standalone comparison catalogs and controls are removed.
The approved neutral pose is now maintained in
`commu_motion/config/neutral_pose_fit.json`, independent of the legacy output tree.
