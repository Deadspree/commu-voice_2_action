# commu-voice_2_action

Speech-driven body and facial animation for CommU. The current application turns
text or a recorded WAV into EMAGE body motion, optionally generates Audio2Face
facial animation, retargets both to CommU and plays them with synchronized speech
in Unity.

## Start the Unity application

Open `simulation/unity/commu`, choose **CommU → EMAGE → Open Sentence to Motion**,
then press **Play**. Enter a sentence or choose a WAV and select **Generate & Play**.
The scene is `Assets/Scenes/EmageSentence.unity`.

Sentence generation now uses **Kokoro Puck**, the selected male voice. **Load
example** plays a prepared Puck speech/body clip; **Generate & Play** creates a new
clip from your sentence. See [Kokoro speech integration](docs/kokoro_speech_motion.md).

The configured local model interpreters are already installed on this Mac. Unity
uses it automatically. Controls, prerequisites and saved outputs are documented
in [the sentence-scene guide](emage_face_test/docs/SENTENCE_SCENE.md).

The same scene supports **body-only real-robot playback** using **Enable robot
output**. It shares the saved Joint Check calibration, validates clips against
physical limits, and coordinates body commands with Unity speech playback.
Hardware output starts disabled. See [body hardware playback](docs/body_hardware_playback.md)
for controls, calibration, timing and offline validation.

Speech currently plays through the Mac/Unity output. Robot-speaker integration was
stopped after finding a mismatch between the supplied manual and the installed
controller; see the [speaker investigation](docs/robot_speaker_investigation_2026-12-24.md).

An isolated [Qwen3-TTS benchmark](docs/qwen_tts_benchmark.md) records local expressive
speech generation timings and sample WAVs on this M5 Mac. Benchmarks do not connect
to the robot.
The [Kokoro benchmark](docs/kokoro_tts_benchmark.md) compares a lighter local model
against Qwen and Samantha and includes three English voice samples.

## Check the real robot against Unity

Choose **CommU → Hardware → Open Joint Check** and press **Play** to compare
individual hardware joints with the Unity model. Hardware output starts disabled;
the scene provides front/side views, joint mapping and calibration controls, and
explicit selected-joint, zero-pose and startup-pose commands.
See [the joint-check guide](tests/commu_check/README.md) for setup and offline validation.
The [hardware integration handoff](docs/hardware_commu_handoff_2026-12-24.md)
records the saved calibration, robot configuration, implementation decisions and remaining limitations.

## Project layout

| Folder | Purpose |
| --- | --- |
| `commu_motion/src/` | Audio preparation, EMAGE inference, posture correction, IK and worker orchestration |
| `commu_motion/config/` | Approved human-to-CommU neutral-reference geometry |
| `emage_face_test/src/` | Audio2Face, face rendering, MediaPipe evaluation and compatibility tools |
| `emage_face_test/config/` | Model-download manifest, posture offsets and idle clip |
| `motion_tracking/` | Existing MediaPipe-to-CommU tracking and facial mapping |
| `simulation/unity/commu/Assets/CommU/SpeechMotion/src/` | Scene coordinator, shared rig/preview, process, playback, video and UI services |
| `simulation/unity/commu/Assets/CommU/Hardware/` | Shared robot calibration, HTTP commands, body clip validation and dispatch |
| `tests/` | Framework unit tests and optional Unity integration checks |

See [the architecture guide](docs/architecture/speech_motion.md) and
[contribution guide](CONTRIBUTING.md) for component ownership and quality checks.

## Setup

### 1. Install Miniforge3 (conda)

If you don't already have Miniforge3 installed, download and install it.

**Ubuntu / Linux (x86_64):**

```bash
# Download the installer
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh

# Run the installer (accept the license and default install location ~/miniforge3)
bash Miniforge3-Linux-x86_64.sh
```

**Ubuntu / Linux (ARM64 / aarch64):**

```bash
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
```

**macOS (Apple Silicon / arm64):**

```bash
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh
bash Miniforge3-MacOSX-arm64.sh
```

**macOS (Intel / x86_64):**

```bash
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-x86_64.sh
bash Miniforge3-MacOSX-x86_64.sh
```

After installation, restart your terminal (or run `source ~/.bashrc` on Ubuntu/Linux, or `source ~/.zshrc` on macOS) so `conda` is available.

> **Note:** If you prefer not to auto-activate conda's base environment on every shell, run `conda config --set auto_activate_base false` after installing.

### 2. Create and activate the conda environment

```bash
conda create -n commu-voice-2-action python=3.11 -y
conda activate commu-voice-2-action
```

### 3. Register the local application packages

Run from the repository root in the existing Conda environment:

```bash
python -m pip install --config-settings editable_mode=strict -e ./commu_motion -e ./emage_face_test
python -m commu_motion --help
```

Unity's configured model interpreter must also have the two local packages
registered. Registration preserves the flat `src/` layout; rerun it after adding
new Python modules. It does not download EMAGE or Audio2Face model weights.
Model-runtime requirements are in `emage_face_test/requirements/runtime.txt`;
see [the tool guide](emage_face_test/README.md) and
[Audio2Face guide](emage_face_test/docs/AUDIO2FACE.md) for assets and prerequisites.

## Human motion tracking → Unity CommU

Use MediaPipe Face Landmarker for expressions/head rotation and Pose Landmarker
for torso/arms. The ready-to-run scene is
`simulation/unity/commu/Assets/Scenes/MediaPipeTracking.unity`.

```bash
conda activate commu-voice-2-action
# Already installed locally. On another machine, install tracking dependencies only:
python -m pip install mediapipe==1.1.1 opencv-contrib-python==5.0.0.93 numpy
python -m motion_tracking.download_models
python -m motion_tracking.track --camera 0
```

Open **MediaPipeTracking** in Unity and press **Play**, then run the tracker from
this repository root. Face the camera with shoulders, elbows, and hips visible;
hold a neutral posture for the first 20 valid frames. Head calibration requires
only your face; body calibration requires shoulders and hips. Use `--head-only`
to test the head and expressions with the body held still. Press **C** in the preview
to recalibrate or **Q** to stop. On macOS, grant your terminal camera permission
if prompted. Change `--camera 0` to another index if needed.

The tracking scene disables the original random-motion and dataset collectors;
`SampleScene` is unchanged. The receiver owns the existing joint controller while
active and disables its automatic eye-look-at behavior. Inspect the
**MediaPipeTracking** object's **Status** field to diagnose connection issues.

For recorded input:

```bash
python -m motion_tracking.track --video /absolute/path/performance.mp4
python -m motion_tracking.track --camera 0 --record motion_tracking/recordings/targets.jsonl
```

See [the tracking guide](motion_tracking/README.md) for calibration, motion tuning,
recording actual applied angles, limitations, and tests. Use the tracking-only
installation command above for webcam tracking. OpenCV's contrib package replaces
`opencv-python`; do not install both into one environment.

## Facial animation and source-posture tools

Use `python -m emage_face_test.<tool>` for source generation, rendering, evaluation
and replay tools. See [the folder/tool guide](emage_face_test/README.md).
[Posture correction](emage_face_test/docs/POSTURE.md) uses a fixed calibrated
profile before both skeleton visualization and robot retargeting.

## Earlier research systems

Legacy ACE, pose-estimation, conversation, motion-prior, HuBERT/Transformer
speech-to-motion and video-generation projects have been removed, together with
their dedicated Unity scenes and RunPod/lab deployment helpers. [Recovery instructions](docs/legacy.md) identify the pre-cleanup
Git snapshot and the separately archived model weights. Existing datasets,
experiment outputs and external weight archives are preserved.
