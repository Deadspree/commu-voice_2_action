# Kokoro Puck in the speech-motion scene

The sentence scene now generates speech using **Kokoro's Puck male voice
(`am_puck`)**, American English, speed **1.0×** by default. EMAGE consumes that
generated speech, and Unity plays the same prepared audio with the resulting
body motion. A new voice changes the audio supplied to EMAGE, so motion is
generated again from Puck's delivery.

## Try it

1. Stop Unity Play mode, reopen **CommU → EMAGE → Open Sentence to Motion**, then
   press **Play**.
2. Choose **Load example**, then **Play**, to hear the prepared Puck greeting and
   see its generated motion immediately.
3. Enter your own sentence and choose **Generate & Play** for new Puck speech and
   motion. **Puck: 1.00×** is the speed slider; it affects the next generation.
4. To compare physical movement, use the existing **Enable robot output** control.
   Hardware output starts disabled. The new example's nine body channels fit the
   saved hardware bounds and command-speed caps.

The example is saved at
`outputs/emage_sentence/kokoro_puck_example_20261224/`. It contains Puck's 32-word
greeting, approximately 9.925 seconds of speech, complete EMAGE source poses and
the retargeted clip. The existing upright/original demonstration buttons still
load their previously saved recordings.

Puck is loaded on the first sentence and stays resident for subsequent requests
in that Play session. The status area displays voice loading/readiness. The first
request includes library/model warmup; later speech synthesis can use the measured
warm performance from the [Kokoro benchmark](kokoro_tts_benchmark.md). EMAGE still
needs its own inference/retargeting time after audio preparation.

WAV-file input uses the selected recording directly. Previously saved jobs play
their saved audio. The same audio DSP timeline, hardware mappings and per-joint
speed calibration apply to the resulting body clip.

Audio plays through Unity's/Mac's selected audio output. Robot-speaker work was
stopped at the user's request: the installed controller lacks the manual's
`PlayWavInfo`/`play_wav` interface. Its documented automatic lip sync has not been
verified on this controller. No speaker integration or facial remapping was added.
See the [speaker investigation](robot_speaker_investigation_2026-12-24.md) for the
verified interfaces, timing limitations and cleanup status.

## Framework ownership

- `commu_motion/src/audio.py` selects the requested synthesizer and prepares
  shared 16 kHz, mono PCM16 audio for EMAGE and synchronized playback.
- `commu_motion/src/kokoro.py` is the lightweight client. It does not import MLX
  into the EMAGE environment.
- `commu_motion/src/kokoro_runtime.py` runs in `.venv-kokoro-tts`, owns the resident
  model and English pronunciation pipeline, and generates all speech locally.
- `KokoroSpeechSession.cs` owns that process for the Unity Play session. Its
  private request/reply directory is below
  `outputs/emage_sentence/.speech_sessions/<session-id>/`. No network port opens.
- `GenerationSession` continues to own each motion job. Cancelling a job discards
  its pending speech reply while keeping the voice ready for the next request.
  Leaving Play mode stops generation and the owned speech process. A parent
  process monitor also exits the worker if Unity terminates unexpectedly.

Completed speech writes `speech_native.wav` (24 kHz), `speech_raw.wav` (16 kHz),
and `speech_synthesis.json` before audio/timeline preparation. Metadata records
voice, speed, model revision, worker PID and inference timing. The completed
`result.json` also identifies `speechBackend`, `speechSpeed` and `speechSynthesis`.
No new playback is published until the enabled motion workers validate as before.

Kokoro failures are reported; another engine is never silently substituted.
Old JSON requests that explicitly name Samantha or another macOS voice retain
their macOS behavior. An older scene's serialized Samantha value is migrated to
Puck when its selected engine is Kokoro.

CLI sentence requests default to Puck and can explicitly specify:

```json
{
  "sentence": "Hello! It is nice to meet you.",
  "speechBackend": "kokoro",
  "voice": "am_puck",
  "speechSpeed": 1.0,
  "includeFace": false
}
```

Unity supplies its private `speechSessionFolder` automatically. CLI requests
without one use an owned one-shot Kokoro subprocess and pay startup cost each
time. Kokoro speed is a multiplier, not an exact words-per-minute target.
`wordsPerMinute` remains available for explicit legacy macOS requests.

## Installed environment

The existing model and environment are already installed on this workspace.
For another Apple Silicon Mac, install/register them separately from EMAGE:

```sh
uv venv --python .venv-emage/bin/python .venv-kokoro-tts
uv pip install --python .venv-kokoro-tts/bin/python -r commu_motion/requirements-kokoro.txt
uv pip install --python .venv-kokoro-tts/bin/python --no-deps \
  --config-settings editable_mode=strict -e ./commu_motion
uv pip install --python .venv-emage/bin/python --no-deps \
  --config-settings editable_mode=strict -e ./commu_motion
.venv-kokoro-tts/bin/python scripts/benchmark_kokoro_tts.py --download-only
```

The model lives under `emage_face_test/assets/kokoro_82m_bf16/`, including the Puck
voice pack. PyTorch 2.10 is pinned only in the Kokoro environment for pronunciation
dependency compatibility. EMAGE's existing dependencies are separate.

Model-free tests cover engine selection, WAV preparation, session reuse,
per-request failure, cancellation, and rejection of unrelated session paths.
`scripts/validate_framework_unity.py` also checks real Puck text-to-motion
generation, native/normalized speech, resident process reuse, speed provenance,
playback and scene teardown in an isolated Unity project. Hardware stays disabled.
