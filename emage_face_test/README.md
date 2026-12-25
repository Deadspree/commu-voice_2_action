# EMAGE face → existing MediaPipe → CommU visual test

This directory in the existing repository contains an actual eight-second EMAGE sample, a fixed-head face
render, MediaPipe detections, and replay commands for your existing Unity rig.
The existing `motion_tracking` module is imported directly from the repository. Its exact `motion_tracking.retarget.Retargeter`
maps the detected blendshapes. Only the five facial joints are replayed; the nine
body/neck targets are neutral. No ACE training is involved.


## Folder layout

```text
emage_face_test/
├── src/                  # Python generation, rendering, tracking and adapters
├── config/               # Posture offsets, neutral clip and pinned asset manifest
├── tests/                # Model-free tool and compatibility tests
├── docs/                 # Unity scene, Audio2Face and posture guides
├── requirements/         # Model-runtime requirements and captured environment
├── licenses/             # Third-party notices
├── scripts/              # Desktop replay launcher
├── assets/               # Downloaded models; local and ignored by Git
├── outputs/              # Prepared visual-test artifacts; local and ignored
└── .cache/               # Download/render caches; local and ignored
```

From the repository root, register the local source packages in the existing
Conda environment (dependencies are unchanged):

```sh
python -m pip install --no-deps --config-settings editable_mode=strict -e ./commu_motion -e ./emage_face_test
```

Use `python -m emage_face_test.<tool>` for commands. Source files have moved out
of this folder's root; the former `python emage_face_test/<tool>.py` paths have
been replaced by these module commands.

## Inspect the test

- `outputs/emage/speech.wav`: first eight seconds of the official Scott example.
- `outputs/emage/motion.npz`: actual pretrained EMAGE output, 240 frames at 30 fps.
- `outputs/emage/face.mp4`: shaded mesh face with original speech audio.
- `outputs/evaluation/tracking.mp4`: face with detected landmarks, facial joint
  targets in degrees, and original audio.
- `outputs/evaluation/packets.jsonl`: existing Unity receiver protocol.
- `outputs/evaluation/detections.jsonl`: raw MediaPipe blendshape scores per frame.
- `outputs/evaluation/summary.json`: detection coverage and mapped joint ranges.

## Watch CommU

Use your existing Conda environment. The environment installed on this computer
is named `commu-voice-2-action` (with hyphens). From the repository root:

```sh
conda activate commu-voice-2-action
python -m emage_face_test.replay_unity
```

Replay uses only Python standard-library modules; no extra packages are needed
to play the prepared sample. Start Unity Play mode first as described below.

1. Open the existing Unity project:
   `/Users/lequangminh/Documents/Works/commu-voice_2_action/simulation/unity/commu`.
2. Open `Assets/Scenes/MediaPipeTracking.unity`, disconnect gamepads, and press Play.
3. Double-click `scripts/Preview in Unity.command`, then press Return.
   Or run `python -m emage_face_test.replay_unity` from this directory.
4. Replay sends facial targets to `127.0.0.1:5055` and plays `speech.wav` locally.
   Audio and command playback start together, but the audio device/Unity add
   independent latency; this is an approximate visual preview, not a timing benchmark.
   After the clip, the existing receiver's normal stale timeout returns it to neutral.

Offline evaluation sends no commands. Replay requires the existing Unity receiver
to be running; it does not confirm that Unity received/applied the commands.
For an applied-pose recording use the receiver's existing **Record Applied Angles** option.

## What this sample establishes

MediaPipe detected a face in all 240 frames. This establishes that the rendered
mesh can pass through the tracker, not that every inferred expression is correct.
The mouth target spans approximately 0.23–2.91 degrees and the eyelid target
2.64–12.92 degrees with your unchanged mapping. Inspect whether that is enough
visible movement on CommU before adjusting thresholds or gains.

EMAGE's two eye-rotation channels are constant in this generated sample.
The renderer has no textured pupils/irises. MediaPipe nevertheless estimates
eye-look scores, so the resulting eye movements must not be interpreted as
validated EMAGE gaze. Eyelid motion also needs visual inspection for false blinks.
The preview deliberately retains those raw estimates so you can see the complete
current mapping's behavior; no artificial eye animation has been added.

## Generate another sample

Run commands from the repository root:

```sh
python -m emage_face_test.generate_motion --audio /absolute/path/to/speech.wav --seconds 8
python -m emage_face_test.render_face
python -m emage_face_test.evaluate_video
python -m emage_face_test.replay_unity
```

The first three commands replace the default sample outputs. Render on a normal
macOS desktop session: the OpenGL renderer needs access to the local display.
Generated body/head motion is held neutral only in the face render. Jaw motion,
expression coefficients, and eye rotations are retained. The original motion file
still contains all generated body motion.

For a live tracker preview using the existing entrypoint:

```sh
python -m emage_face_test.track_video emage_face_test/outputs/emage/face.mp4
```

That optional entrypoint runs the project's `--head-only` mode (head plus face)
and does not play audio; the five-joint-only replay above is the main test.

## Dependencies and source

Use the existing Conda environment for playback and tracking. Additional packages
for generating and rendering new samples are declared in `requirements/runtime.txt`;
`requirements/runtime.lock.txt` records the environment that produced the supplied sample,
not a lockfile to install over your current Conda environment. EMAGE's old code requires Transformers
4.x; 5.x failed model loading. The test uses CPU inference and a local OpenGL
renderer, avoiding the upstream full Linux/CUDA dependency stack and its removed
`torchvision.io.write_video` entrypoint. Video encoding uses imageio's FFmpeg binary.

- Official EMAGE source: https://github.com/haiyangliu0/character-policy
- Source commit: `c4b7d0d34ad9a64b7d36274990d338e9f1fb4aee`
- Weights: https://huggingface.co/haiyangliu0/emage_audio
- Rendering model: https://huggingface.co/haiyangliu0/emage_evaltools

Downloaded source is under `../third_party/character-policy`. Model assets and generated outputs are local
and ignored by Git. This test does not redistribute or change upstream licenses.

## Sentence-to-motion Unity scene

See [SENTENCE_SCENE.md](docs/SENTENCE_SCENE.md) for the local sentence → speech → EMAGE → CommU scene. Open **CommU → EMAGE → Open Sentence to Motion**, press Play, and enter a sentence.

## NVIDIA Audio2Face facial animation

[Audio2Face setup and usage](docs/AUDIO2FACE.md) describes the downloaded NVIDIA Mark model, local CPU inference, WAV-file input, and the existing MediaPipe-to-CommU facial remapper. Select **Audio2Face** in the Unity sentence scene.
