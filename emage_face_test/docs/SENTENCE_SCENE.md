# Sentence-to-EMAGE Unity scene

Open Unity's **top menu → CommU → EMAGE → Open Sentence to Motion** and press
**Play**. Enter an English sentence, or choose **WAV file → Choose WAV**, and
click **Generate & Play**. Unity prepares speech on this Mac, generates EMAGE
body mocap and the selected facial animation, retargets them to CommU, moves to
the starting pose, then plays speech and movement together.

New scenes default to **body-only** generation. **Audio2Face** is the selected
facial source when facial generation is enabled; **EMAGE** remains selectable.
See [AUDIO2FACE.md](AUDIO2FACE.md) for downloaded NVIDIA models and validation.

The scene is `Assets/Scenes/EmageSentence.unity`. Unity starts the installed EMAGE
Python interpreter automatically; local generation and preview need no terminal
setup or lab connection. Physical speaker playback uses the SSH login described below.

## Controls

The control panel uses 18–20 pixel text, 44-pixel buttons and 28-pixel
checkboxes at its base scale. Controls wrap into extra rows in narrow Game
views and scale up in larger windows. Camera viewports reserve space for the
expanded panel, view titles and playback controls.

* **Generate & Play** runs a new local generation job. The status line shows
  shared audio preparation, then separate body and facial worker progress.
  EMAGE inference/IK and NVIDIA inference/rendering/MediaPipe run in separate
  processes concurrently. Playback starts only after both workers succeed and
  their frame counts, timestamps and joint limits are checked.
* **Facial motion** runs the selected **Audio2Face** or **EMAGE** facial source
  and passes its rendered face through the existing MediaPipe facial mapper.
  It drives eye pitch/yaw, eyelid and mouth channels. It defaults to disabled and
  is unavailable while real-robot body output is enabled.
* **Exclude head motion** holds only the head pitch/yaw/roll joints at neutral.
  Torso, arms, audio, eyes, eyelids and mouth keep playing. It also works on the
  loaded example and during playback; uncheck it to restore head movement
  without regenerating. Saved mocap and retargeted joint angles remain complete.
  The head can still move with the torso because its neutral joint pose is
  relative to the torso.
* **Upright posture** applies a fixed source-motion offset before both the
  skeleton preview and robot IK. It is enabled by default for new generation.
  **Upright demo** / **Original demo** play the same greeting for comparison.
  The checkbox affects new generation; existing clips remain as saved.
  See [POSTURE.md](POSTURE.md) for calibration and provenance.
* **Arms only** holds torso/head at neutral for the generated clip. The four
  arm channels use shoulder-relative wrist IK. **Facial motion** is independent:
  enable both options for arms plus eyes, eyelids and mouth.
* **Puck speed** sets Kokoro's speaking-speed multiplier for the next generation.
  The default is **1.00×**, using the male `am_puck` voice. The model loads for the
  first sentence and stays ready until Play mode ends. See [Kokoro speech
  integration](../../docs/kokoro_speech_motion.md) for setup and saved metadata.
* **Enable robot output** connects body motion, speaker audio through existing
  robot `aplay`, and automatic mouth motion together. Terminal opens if temporary
  SSH authentication is needed; complete login before Play. **Disable robot output**
  stops physical playback. See [robot speaker playback](../../docs/robot_speaker_playback.md)
  for controls and timing limits.
* **Robot volume** adjusts the next robot playback from 0% (mute) to 100%,
  defaulting to 100%. Its slider matches the speaking-speed slider's length.
  Set it while paused; it applies to the next Play/Replay without regenerating
  speech or motion. Saved audio, timing and mouth/body motion are unchanged.
  Muting affects speaker audio only.
* **Load example** loads the verified example without rerunning the model.
  Click **Play** afterward.
* **Play/Pause**, **Replay** and the timeline control the completed clip.
  Seeking pauses playback. **Open output folder** shows saved artifacts.
* **Cancel**, or leaving Play mode, stops this generation job. Completed jobs
  remain on disk. Both workers and their rendering subprocesses are stopped.
  If either worker fails, the other is stopped and no new clip is played.

The left column displays EMAGE's human body skeleton; the middle displays CommU.
Front views are above side views. When facial motion is available, the right
column shows the selected model's rendered face, synchronized with robot/audio
playback, pause, replay and seeking. **Enlarge face** opens a larger view;
**Open face video** opens the audio-muxed video externally. Without facial
motion, the human and robot views occupy two columns.

EMAGE consumes the synthesized audio, not the written sentence directly. This
produces speech-driven gestures, rather than interpreting phrases as literal
robot commands such as “raise your left arm.” Model inference runs locally using
the downloaded weights. Sentence input uses Kokoro Puck speech; WAV input uses
the selected recording directly. Physical output uses the lab robot connection.

## Timing and representation

The speech is never cut to a fixed eight-second window. This preview accepts
sentences up to 1,000 characters and up to 60 seconds of synthesized speech.
Short recordings receive trailing silence to reach four seconds. Playback audio
is then padded by at most one motion frame for 30 Hz alignment.

The official inference code uses 64-frame windows with four seed frames. Input
is padded with silence to whole inference windows to avoid short/remainder
boundary cases; decoded output is cropped to the playback duration. It is not
stretched to a different speed. There are `ceil(duration * 30) + 1` motion states,
including both the first and final playback timestamp.

Local speech, robot preview and embedded facial video use Unity's audio DSP
timeline. Physical speaker playback is coordinated from a remote `aplay` launch
signal and a 0.6-second silent lead-in. That signal does not measure acoustic
onset; device, network and servo latency remain unmeasured. See the
[speaker timing limits](../../docs/robot_speaker_playback.md#timing-limits).

The NVIDIA worker starts directly from the same prepared audio as the body
worker. The optional legacy EMAGE facial worker waits for the body worker's
mocap before rendering, then overlaps the remaining body processing.

Before speech starts, the robot transitions to the clip's initial pose within
its calibrated body/arm/head speed limits. This transition is outside the speech
timeline; physical preparation normally allows about three to four seconds.

The body remapper is the same direct grid IK baseline: actual Base_C ↔ pelvis,
Body_C ↔ Spine1, Face_C ↔ neck, named shoulders and hand tips ↔ named human
shoulders and wrists, and the defined head marker ↔ human head. Part-normalized
wrist/head vectors use rotating torso axes. The approved arms-down reference
is used with rotation rebasing, preserving generated human XYZ motion. No GAN
or motion prior is involved. Root translation is discarded for the fixed base.
Joint angles and per-frame body/arm/head speed limits are checked.

For either facial provider, tracking reads the **silent render** to retain its final
endpoint frame; the audio-muxed video may omit that frame at the audio boundary.
The existing MediaPipe mapper supplies facial smoothing and limits. As in the
original face test, the untextured rendered eyes are not a validated gaze source;
facial quality and head-point IK remain approximations of CommU's capabilities.

## Saved files

Each request has its own folder under `outputs/emage_sentence/`:

| File | Content |
| --- | --- |
| request.json / sentence.txt | Entered text and generation options |
| speech.wav | Mono 16 kHz PCM playback audio |
| speech_raw.wav / speech_native.wav | Synthesized speech before padding: 16 kHz normalized / 24 kHz native Kokoro |
| speech_synthesis.json | Speech engine, voice, speed, model revision and worker timing/provenance |
| motion_upright.npz | Optional corrected source poses used for both skeleton FK and robot IK; raw output stays in motion.npz |
| motion.npz | EMAGE SMPL-X poses [T,165], expressions [T,100], translations, zero body-shape parameters and 30 Hz metadata |
| robot_clip.json | Human body joints and 14 CommU joint-angle channels in degrees |
| result.json | File names, source settings, timing, model hash, IK/facial metrics and workerExecution overlap/provenance |
| status.json | Latest overall stage and separate body/facial progress |
| body_status.json / face_status.json | Individual worker stages |
| body_worker.log / face_worker.log | Separate worker process output |
| body_worker_result.json / face_worker_result.json | Per-worker timing and metrics |
| worker_processes.json | Separate worker process IDs |
| backend.log / tools.log / error.log | Process output and error details, when applicable |
| face*.mp4 / facial_tracking/ | Optional rendered face, MediaPipe packets and detection diagnostics |

The verified example is `outputs/emage_sentence/audio2face_example_20261215` (NVIDIA facial source).
The previous `smoke_20261207` EMAGE example remains available.
No webcam receiver is started by this scene. Physical robot output starts disabled;
**Enable robot output** connects subsequent playback to the shared calibrated
body transport. See [body hardware playback](../../docs/body_hardware_playback.md).
The default **Load example** now uses the new Kokoro Puck body greeting. Facial examples
remain loadable in preview mode.

The scene uses `EmageSentencePlayer.cs`, `EmageSentenceSetup.cs` and the external
playback support of the shared `DirectIkComparison.cs` preview. These scripts
are under `Assets/CommU/SpeechMotion/src/`. The application is `commu_motion/src/`; Unity launches `python -m commu_motion`
with a request-file path, without a shell. `python -m emage_face_test.sentence_pipeline`
remains a compatible launcher. Component ownership and developer checks are in
[the architecture guide](../../docs/architecture/speech_motion.md). Cancellation terminates only this job's isolated process group,
including its TTS subprocesses. The Python coordinator also terminates both
private worker process groups, including their rendering subprocesses.

When a new clip loads, the previous facial preview is cleared before the camera
layout changes. A clip with facial motion disabled uses two columns even if the
previous clip included a facial video. Visibility regression artifacts are in
`outputs/audio2face/arms_visibility_fix_20261218/`.

See the [final project handoff](../../docs/project_handoff_2026-12-25.md) for the
accepted hardware result, validation evidence and remaining work.
