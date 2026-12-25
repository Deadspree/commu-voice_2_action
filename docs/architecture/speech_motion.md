# Speech-to-motion framework architecture

This document covers the current EMAGE/Audio2Face-to-CommU application and its
Unity scene. Retired GAN/motion-prior, pose-estimation, conversation and video
projects, the HuBERT/Transformer trainer and deployment helpers have been
removed; [recovery instructions](../legacy.md) identify their
Git snapshot and archived weights.

## Ownership and dependencies

```mermaid
flowchart TD
    CLI[CLI: configuration, signals, errors] --> Pipeline[MotionPipeline]
    Pipeline --> Audio[SpeechAudioService]
    Audio --> TTS[SpeechSynthesizer / Kokoro Puck client]
    TTS --> SpeechWorker[Owned resident Kokoro worker]
    Audio --> Timing[AudioPreprocessor]
    Pipeline --> Pool[ParallelWorkerPool]
    Pool --> Body[BodyMotionWorker]
    Pool --> Face[FacialMotionWorker]
    Body --> Generator[MotionGenerator / EMAGE adapter]
    Body --> Posture[PostureCorrector]
    Body --> IK[BodyRetargeter / DirectIkRetargeter]
    IK --> Geometry[SmplxSkeleton + GridIK]
    Face --> Providers[FacialSource: NVIDIA or legacy EMAGE]
    Face --> Mapper[Existing MediaPipe facial mapper]
    Pool --> Export[RobotClipAssembler]
    Export --> Store[JobStore: atomic clip/result publication]
```

The Python application lives in `commu_motion/src/`:

| Module | Responsibility |
| --- | --- |
| `contracts.py` | Immutable typed request/data objects and JSON request validation |
| `configuration.py` | Explicit project paths and fixed model/timeline settings |
| `audio.py` | WAV/TTS adapters, resampling, padding and frame alignment |
| `kokoro.py` | Lightweight client for the isolated Kokoro speech runtime |
| `kokoro_runtime.py` | Local Puck model, pronunciation, generation and private session request/reply handling |
| `models.py` | Lazy EMAGE adapter; no model loading at import time |
| `posture.py` | Constant source-pose calibration and application |
| `kinematics.py` | Pure geometric functions and bounded grid IK |
| `retargeting.py` | Approved SMPL-X geometry loading and body-retargeting service |
| `workers.py` | Body/facial job services and facial-source interfaces |
| `processes.py` | Concurrent process-group ownership, failure and cancellation |
| `storage.py` | Job files, atomic JSON status, progress and local-tool execution |
| `export.py` | Timeline/channel validation and Unity clip/result serialization |
| `pipeline.py` | Application orchestration with injectable collaborators |
| `cli.py` | Composition root and process-level error/signal handling |

Stateful boundaries use classes. Mathematical transformations remain pure
functions when they do not own state. Protocols describe model, TTS, retargeting
and facial-source dependencies, allowing tests or another implementation to be
injected without changing orchestration. Avoid creating inheritance hierarchies
for independent services.

The approved reference geometry is checked in at
`commu_motion/config/neutral_pose_fit.json`; runtime no longer needs a calibration
file from the earlier ACE experiment's generated output directory.

## Unity scene composition

`EmageSentencePlayer` lives in `Assets/CommU/SpeechMotion/src/` with its original script GUID,
serialized Inspector field names and public playback commands. It coordinates:

| Class | Owns |
| --- | --- |
| `GenerationSession` | Python process, request, logs, status polling and cancellation |
| `KokoroSpeechSession` | Play-session ownership of the resident Puck worker, readiness, logs and teardown |
| `SynchronizedPlayback` | Local audio or remote speaker coordination, DSP clock, pose transition, pause/replay/seek |
| `FacialPreview` | Video preparation, current-clip readiness and RenderTexture lifetime |
| `SentenceControlPanel` | Presentation, input controls and cached GUI styles |
| `SentencePanelLayout` | Shared control/camera geometry for responsive layouts |

New services are under `Assets/CommU/SpeechMotion/src/` in namespace
`CommU.SpeechMotion`. JSON DTOs retain their existing names and public fields
because Unity JsonUtility serializes fields. The scene coordinator's public
Inspector inputs are retained for existing serialized scenes and scripts;
runtime state is private and exposed through read-only properties.

The shared robot rig, point shader and generated-motion preview also live here.

New sentence requests use Kokoro Puck (`am_puck`, American English, speed 1.0).
The speech runtime is registered in its own `.venv-kokoro-tts` environment. The
EMAGE coordinator sends text through a private directory under the project's
ignored speech outputs; no network listener is started. One model stays loaded
between jobs and shuts down with the Unity owner. Job cancellation discards its
late speech reply without stopping the shared voice. CLI calls without a session
use a one-shot subprocess in the job's process group. Native 24 kHz speech is
preserved and a 16 kHz copy supplies both EMAGE and Unity playback. See
[Kokoro integration](../kokoro_speech_motion.md) for request fields and lifecycle.
`MotionPriorRig` and `DirectIkComparison` retain their historical class names and
script GUIDs for compatibility. Standalone ACE catalogs, comparison playback,
motion-prior collectors and legacy scene menu entries have been removed.

## Shared hardware layer and Joint Check

The speech-motion scene supports physical body, mouth and speaker playback.
Shared services live in `Assets/CommU/Hardware/Runtime/`:

| Class | Responsibility |
| --- | --- |
| `CommUHardwareProfile` / `CommUJointProfile` | Shared calibration, bounds, mappings, speed scales and connection settings |
| `BodyMotionPlan` | Validate and convert the complete nine-channel body clip |
| `AudioMouthPlan` | Derive bounded joint-13 motion from the original audio envelope |
| `HardwareBodyPlayback` | Pose preparation, sparse body/mouth HTTP dispatch, deadlines and pause closure |
| `RobotSpeakerPlayback` | Temporary WAV crop/padding/volume, SCP, SSH login, owned `aplay` and cleanup |
| `CommUJointTransport` / `CommUJointCommands` | HTTP delivery and command serialization |

The moved Joint Check classes retain their `CommU.JointCheck` namespace and
existing script GUIDs for compatibility. See [body hardware playback](../body_hardware_playback.md)
and [speaker playback](../robot_speaker_playback.md) for behavior and limits.

Both scenes reference `Hardware/Config/Commu094.asset`, migrated exactly from
the accepted Joint Check calibration. Runtime edits use copies. Generation and
the 14-channel job format are unchanged; hardware mode uses body-only generation
with facial remapping disabled. The body plan uses joints 0–8; automatic mouth
motion is added separately on joint 13. Eyes and eyelids receive no targets from
this path. `SynchronizedPlayback` coordinates the hardware adapters with the DSP
clock and owns pause/seek/startup transitions.

`Assets/Scenes/CommUJointCheck.unity` is opened through **CommU → Hardware → Open
Joint Check**. Its scene UI and state live under `Assets/CommU/JointCheck/`:
`CommUJointCheck` owns preview/command state and `CommUJointCheckPanel` owns
controls. It uses the profile, command and transport classes from the shared
`Hardware/Runtime/` folder. It uses an isolated clone
of the shared prefab; generation, speech playback and existing controller limits
are unchanged.

The Joint Check scene starts with hardware disabled and uses explicit Send or
idle-off controls to issue requests. The speech scene also starts disabled;
enabling it starts/reuses speaker login, and Play performs pose preparation and
coordinated playback. Preview angles use the selected hardware ID,
actual Unity transform axis and prefab direction/offset calibration. Commands
must fit both hardware and mapped Unity limits. This exposes the existing torso
enum/axis naming inconsistency without changing numerical framework behavior.
The preview estimates commanded motion; it does not read servo positions.

See [the joint-check guide](../../tests/commu_check/README.md) and the model-free,
fake-transport Play-mode harness in `tests/unity/CommUJointCheckValidation.cs`.

## Compatibility and model/data preservation

- `python -m emage_face_test.sentence_pipeline --request ...` retains the legacy module API.
- Register local source packages with `python -m pip install --no-deps --config-settings editable_mode=strict -e ./commu_motion -e ./emage_face_test` from the repository root.
  Each subproject explicitly maps its logical package name to its flat `src/`
  folder; there is no repeated project-name directory inside `src`. Strict
  editable installs preserve imports from any working directory. Rerun installation
  after adding modules. The root distribution aggregates shared dependencies.
- The preferred entry point is `python -m commu_motion --request ...`.
- The Unity launcher uses the preferred entry point in the existing installed
  interpreter, with both flat source packages registered in it. Unity includes
  the repository in `PYTHONPATH` for the existing tracker imports.
- Previous function imports in `sentence_pipeline.py`, `posture_offset.py`,
  and `parallel_workers.py` delegate to the new core.
- Rendering and tracking tools live in `emage_face_test/src/`.
  Configs are in `emage_face_test/config/`; docs, dependency lists and notices
  are in `docs/`, `requirements/` and `licenses/`. Large assets and outputs stay
  at their existing locations; no weights, datasets or saved clips are moved.
- `motion.npz` stays raw; `motion_upright.npz` stays the optionally corrected
  source. Coordinate conventions, calibrated offsets, model settings, joint
  order, frame rate, joint limits and speed limits are unchanged.
- Arms-only and facial enablement remain independent. The NVIDIA worker starts
  from shared audio in parallel with the body worker. Legacy EMAGE facial
  rendering retains its explicit body-mocap dependency.
- A successful worker alone cannot publish playback. The assembler validates
  dimensions, hierarchy, timing and channel limits before writing `result.json`.
- Facial video readiness belongs to the loaded clip, preventing a stopped native
  VideoPlayer from leaving a stale panel over a body-only robot view.

## Validation

Default tests are model-free and require no private motion recordings, model
weights, lab server, API keys or Unity installation. They exercise service
composition, WAV conversion, timing, body/facial independence, posture and arm
invariants, failed workers, cancellation and atomic publication.

On this workspace, pre-refactor numerical snapshots were captured for all four
upright-on/off × arms-only-on/off modes. Refactored poses, human joint positions,
parent hierarchies and robot angles match those snapshots exactly. Optional real
Unity validation also checks old saved jobs, new parallel NVIDIA jobs, audio/video
synchronization, seeking, body-only layout and cancellation.

The real integration runner requires the existing downloaded assets, interpreter
and original/upright/NVIDIA example jobs:

```sh
python scripts/validate_framework_unity.py
```

It copies the small Unity project into a temporary validation project and keeps
the working scene untouched. Runtime results are saved below
`outputs/emage_sentence/framework_refactor_validation_20261222/`.

## Physical speaker output

The shared Unity hardware layer now includes `RobotSpeakerPlayback` behind
`IRobotSpeakerPlayback` and `AudioMouthPlan`. The scene preloads a cropped, padded
WAV through SCP, prepares the hardware pose, then gates the robot's existing
`aplay` over SSH and starts the body/preview timeline after its silent lead-in.
Mouth motion is generated from the audio envelope and merged with body segments;
no facial model is involved. Authentication uses normal Terminal SSH login and a
temporary control socket, without saving passwords or deploying a helper. The
single Enable robot output control also starts/reuses speaker login; no separate
speaker controls are exposed in the playback panel.

Robot volume is a serialized scene setting (0–1, default 1), passed through
`IRobotSpeakerPlayback.Volume`. The WAV encoder applies that gain only to the
cropped temporary upload. `AudioMouthPlan` still reads the original audio, so
volume changes do not change generated body/mouth motion or timeline length.
The playback panel accepts changes while paused and labels them for next playback.

```mermaid
flowchart LR
    Media[Prepared WAV and body clip] --> Sync[SynchronizedPlayback]
    Sync --> Speaker[RobotSpeakerPlayback: crop, gain, prefix, transfer]
    Speaker --> Aplay[Existing robot aplay over SSH]
    Media --> Mouth[AudioMouthPlan]
    Mouth --> Dispatch[HardwareBodyPlayback]
    Sync --> Dispatch
    Dispatch --> Controller[Existing HTTP robot controller]
```

See [robot speaker playback](../robot_speaker_playback.md) for lifecycle ownership,
error handling and the limits of physical start synchronization.

The [final project handoff](../project_handoff_2026-12-25.md) records the current
accepted workflow and distinguishes user-confirmed physical behavior from
software checks and unmeasured timing.
