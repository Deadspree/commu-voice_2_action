# NVIDIA Audio2Face → MediaPipe → CommU

The local Unity speech scene now offers **Audio2Face** as its default facial
animation source. EMAGE continues to generate body/arm/head motion. Facial
retargeting uses the existing `motion_tracking.retarget.Retargeter` unchanged.

## Use in Unity

1. Open **CommU → EMAGE → Open Sentence to Motion** and press Play.
2. Choose **Sentence** for macOS text-to-speech, or **WAV file → Choose WAV**
   for a recording. The same audio drives the body, face and audio playback.
3. Enable **Facial motion**, select **Audio2Face**, then **Generate & Play**.

**Load example** loads the verified NVIDIA example without regeneration.
**EMAGE** remains available in the facial-source selector. **Exclude head motion**
still holds the robot's head joints neutral while facial motion continues.
**Arms only** holds the torso/head joints neutral while allowing facial motion.
Enable both **Arms only** and **Facial motion** to animate arms and face together.

EMAGE body inference/remapping and NVIDIA facial inference/rendering/MediaPipe
run concurrently in separate worker processes. Their progress appears separately.
Unity waits for both to finish, checks their shared 30 Hz timeline, and then plays
the merged robot motion and speech. A failed or cancelled worker prevents new
playback and stops the other worker.

The right-hand **NVIDIA Audio2Face output** panel shows the actual generated face
render in sync with the robot/audio. **Enlarge face** opens a larger view;
**Open face video** opens the video with audio. Pause, replay and seeking also
control the embedded facial video.

Unity launches the installed Python interpreter automatically. Everything runs
on this Mac; no lab machine, NVIDIA cloud API or uploaded speech is involved.

## Model and assets

* Official weights: [NVIDIA Audio2Face-3D v2.3 Mark](https://huggingface.co/nvidia/Audio2Face-3D-v2.3-Mark),
  revision `5451728e07378df93b04523279e134a9993ae71b`.
* Matching geometry: [NVIDIA Maya-ACE Mark v2 / topo1](https://github.com/NVIDIA/Maya-ACE/blob/release/2.0/sample_project/README.md),
  revision `f0dc13670952c495450dab1655c94e9056c9d7d9`.
* Runtime: ONNX Runtime 1.32.0, CPUExecutionProvider, using the official ONNX
  network directly. The adapter implements the necessary geometry processing
  on CPU for Apple Silicon. NVIDIA's packaged CUDA/TensorRT SDK targets
  Windows/Linux GPU systems; it is not required by this adapter.
* Model licence: [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
  SDK/Maya-ACE MIT notices are retained in `AUDIO2FACE_NOTICES.txt`.

Assets are under `emage_face_test/assets/audio2face_mark_v2_3/`, ignored by Git.
`emage_face_test/config/audio2face_assets.json` pins each download URL, byte size and SHA-256. To verify
or recover the downloads using the existing interpreter:

```sh
.venv-emage/bin/python -m emage_face_test.download_audio2face
```

Existing files with unexpected hashes are rejected rather than overwritten.
The Maya ASCII file is parsed only for mesh arrays and transforms; no Maya
commands or embedded scripts are executed. A derived topology cache is saved
alongside the assets.

## Processing

The pipeline is:

```
16 kHz mono speech
  → official Audio2Face ONNX network
  → Mark skin/tongue PCA geometry, jaw and eye rotations
  → matching Mark face render at 30 fps
  → existing MediaPipe FaceLandmarker and motion_tracking Retargeter
  → five CommU facial joints, merged with the existing nine body joints
```

Audio windows are 8,320 samples, centred with the configured 4,160-sample
offset. Windows advance at 30 Hz using rational sample positions; out-of-range
samples are zero-padded. Input strength and skin composition/smoothing follow
the model configuration and [NVIDIA SDK animator](https://github.com/NVIDIA/Audio2Face-3D-SDK).
The network emits 301 values: 272 skin PCA, 10 tongue PCA, 15 jaw-reference-point
deltas and four eye-rotation values. These are geometry coefficients, not
MediaPipe blendshapes. The rendered frames are therefore passed through the
existing tracker, rather than feeding the 301 values directly to CommU.

Conditioning uses the supplied neutral style (`g2a_neutral`, frame 33) and zero
explicit emotion controls. Audio2Emotion is not included. Optional SDK random
saccades are omitted; the eye pose uses network predictions and configured
rotation offsets. Eye coloration is a simple rendering aid on the supplied eye
geometry. Generated gaze and tracker responses should be inspected visually;
audio does not measure the speaker's real gaze.

The silent render retains every endpoint frame and is used for tracking.
The audio-muxed preview may end one frame earlier because audio ends at the
final state timestamp. The five facial channels are eye pitch, right eye yaw,
left eye yaw, eyelid and mouth. No changes were made to the existing remapper's
limits, gains, smoothing or blink rules.

## Files and direct WAV use

Each Unity job saves its normal body mocap and playback clip. With Audio2Face
selected it additionally saves:

* `audio2face/coefficients.npz`: timestamped 301-value network outputs.
* `audio2face/face_silent.mp4`, `face.mp4`, `face_preview.png`: facial renders.
* `audio2face/audio2face_report.json`: model identity, provider, timing and settings.
* `facial_tracking/`: MediaPipe packets, detections and robot-angle diagnostics.
* `body_worker.log`, `face_worker.log`: separate process output.
* `body_status.json`, `face_status.json`: separate progress.
* `result.json`: selected facial provider, Audio2Face provenance, preview paths
  and `workerExecution` process IDs, start/end times and overlap seconds.

The original selected recording is copied to `source_audio.wav` for WAV jobs.
Stereo recordings are mixed to mono and resampled to 16 kHz; the source file is
never modified. The existing EMAGE minimum-duration padding still applies to
combined body/face jobs. Speech-rate controls apply to sentence synthesis only.

To generate just a face video from a WAV:

```sh
.venv-emage/bin/python -m emage_face_test.audio2face \
  --audio /absolute/path/to/voice.wav \
  --output outputs/audio2face/my_voice
```

To run the existing MediaPipe mapper over that face:

```sh
.venv-emage/bin/python -m emage_face_test.evaluate_video \
  --video outputs/audio2face/my_voice/face_silent.mp4 \
  --audio /absolute/path/to/voice.wav \
  --output outputs/audio2face/my_voice/facial_tracking
```

The verified Unity example is `outputs/emage_sentence/audio2face_example_20261215`.
Validation details and a Unity screenshot are in
`outputs/audio2face/validation_20261215/`. The six-second example had 204/204
MediaPipe detections; body joint commands matched the previous EMAGE sample
exactly when driven by the same audio. All generated robot angles remained
within existing limits. This checks the pipeline and timing, not a claim of
perceptual accuracy for every utterance.


## Parallel arms-and-face validation (2026-12-18)

A real 204-state, 30 Hz arms-only job with facial motion enabled ran the body
and NVIDIA facial workers concurrently. Torso/head channels remained zero;
all five facial channels changed. Unity validation checked that playback waited
for both workers, the embedded NVIDIA video advanced with the audio/robot clock,
seeking worked, and cancellation stopped both worker processes. The tested job,
metrics and screenshot are recorded in
`outputs/audio2face/parallel_validation_20261218/validation.json`.
