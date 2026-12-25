# CommU speech-to-motion project handoff — 2026-12-25

## Accepted result

The Unity sentence scene now runs the complete text/WAV-to-physical-robot workflow:
Kokoro Puck speech, EMAGE body motion, calibrated body output, robot-speaker audio
and automatic mouth movement. The user reported **“it works nicely”** after the
speaker implementation. The subsequent UI refinements combine physical output
under one button and add a compact volume slider aligned with speaking speed.

Physical feedback is qualitative. Tools verified the real audio path and tested
body/mouth coordination with fake transports; acoustic onset and servo position
were not instrumentally measured. Earlier user comparisons established that the
body motion was accurate and the shared 0.5 speed calibration matched well.

Working repository:

```text
/Users/lequangminh/Documents/Works/commu-voice_2_action
```

## Run the current workflow

1. Open `simulation/unity/commu` in Unity, choose **CommU → EMAGE → Open Sentence
   to Motion**, and enter Play mode.
2. For physical playback, choose **Enable robot output**. Body, speaker and mouth
   output are controlled together. Hardware starts disabled; local preview uses
   the Mac/Unity audio output.
3. If Terminal opens for SSH authentication, complete login before Play. An
   existing login is reused, and the temporary master expires after ten minutes
   idle. There is no separate speaker/login button in the panel.
4. Choose **Load example → Play**, or enter a sentence and select **Generate &
   Play**. The saved example uses Puck and already has matching body motion.
5. Set **Robot volume** while paused. It affects the next Play/Replay without
   regenerating speech or motion. **Pause**, **Replay**, seeking and **Disable
   robot output** operate on the coordinated playback.

On another checkout, model weights, environments and saved example outputs must
be installed/copied separately; these large local assets are ignored by Git.
See [Kokoro setup](kokoro_speech_motion.md), the
[scene guide](../emage_face_test/docs/SENTENCE_SCENE.md) and
[speaker guide](robot_speaker_playback.md).

## Current settings and behavior

| Setting | Current value / behavior |
| --- | --- |
| Speech engine / voice | Kokoro, male Puck `am_puck`, American English `a` |
| Speaking speed | Default 1.0×; panel range 0.7–1.5×; applies to the next generation |
| Robot volume | Default 100%; range 0–100%; applies to the next playback |
| Hardware output | Disabled initially; single Enable/Disable robot output control |
| Facial generation/remapping | Disabled by default and suppressed in hardware mode |
| Mouth motion | Local RMS audio envelope, joint 13 only, independent of facial remapping |
| Body joints | Hardware 0–8, using the shared calibration and 100 ms sparse segments |
| Eyes / eyelids | No commands from the speech-to-hardware path |
| Saved speed scales | 0.5 on all 14 calibrated joints |
| Body preparation | Move to the clip's first/resume pose; normally allow about 3–4 seconds |
| Speaker lead-in | 0.6 seconds of silence before the uploaded speech |
| Speaker start adjustment | Default 0 seconds; profile range ±0.25 seconds |

The volume slider uses the same width and alignment as speaking speed. It scales
the temporary uploaded WAV only. Original recordings, timing and generated
body/mouth motion are preserved. At 0% the speaker is silent while motion still
follows the original audio. It does not change the robot mixer or Mac volume.
It is an attenuation control, not amplification beyond the original WAV level.

Native speech is saved at 24 kHz, with prepared mono 16 kHz PCM16 audio used for
EMAGE/playback. Puck stays resident for a Unity Play session after its first load.
Heart (`af_heart`) and Bella (`af_bella`) were auditioned, but neither replaced
Puck in the application. Changing the Inspector voice string alone does not
switch this worker: the current Kokoro framework validates/migrates to Puck.
Qwen and Samantha benchmark recordings remain historical comparisons.

## Code ownership and folder structure

```text
commu_motion/src/
  audio.py, kokoro.py, kokoro_runtime.py   # Speech and shared audio preparation
  pipeline.py, workers.py, export.py      # Generation and validated job output

simulation/unity/commu/Assets/CommU/
  Hardware/
    Config/Commu094.asset                 # Shared calibration and connections
    Runtime/
      CommUHardwareProfile.cs
      CommUJointProfile.cs
      CommUJointCommands.cs
      CommUJointTransport.cs             # Existing controller HTTP commands
      BodyMotionPlan.cs                  # Nine body channels and clip validation
      AudioMouthPlan.cs                  # Calibrated audio-envelope mouth motion
      HardwareBodyPlayback.cs            # Body/mouth preparation and dispatch
      RobotSpeakerPlayback.cs            # WAV gain/crop, SCP, SSH/aplay, cleanup
  JointCheck/                            # Calibration/comparison scene UI
  SpeechMotion/src/                       # Generation, playback coordinator and UI
```

`EmageSentencePlayer` connects the services; `SynchronizedPlayback` coordinates
preload, pose preparation and timeline start. `SentenceControlPanel` owns the
controls and `SentencePanelLayout` reserves their screen space. The hardware layer
remains inside the Unity project. No further folder restructuring was done for
speaker or volume support.

The shared profile preserves the accepted directions, offsets, bounds and speed
scales, including the hardware head-roll/yaw 7/8 ↔ Unity 8/7 permutation. Do not
reapply server gearing or replace the calibration with generic manual defaults.
See [body hardware playback](body_hardware_playback.md) and the
[earlier calibration handoff](hardware_commu_handoff_2026-12-24.md).

## Robot connection and deployment state

The configured robot is **commu-094**:

```text
SSH:        root@10.0.1.243
HTTP POST:  http://10.0.1.243:11920/post
Controller: /home/root/CommU/server/WebSocketCommUManager
```

The supplied SDK/manual is at `/Users/lequangminh/Works/Lab/commu/`.
Inspection found existing `AudioPlayer`, `aplay` and a WAV-to-LAB helper, but no
installed `PlayWavInfo` class. A direct test of the manual's `play_wav("test")`
command returned HTTP 200 with application failure `isSuccess: -1` and
`Cannot serialize command=...`. HTTP 200 was not playback acceptance. The current
implementation therefore uses existing SSH/SCP/aplay rather than that API.
See the [investigation record](robot_speaker_investigation_2026-12-24.md).

No robot controller source, JAR, service, configuration or authorized key was
changed/installed for speaker playback. No password is stored in the project.
Normal SSH authentication occurs in Terminal. The project executes single-use
shell commands and copies uniquely named WAV data to robot `/tmp`; it installs no
helper script or new program there. Normal completion/cancellation removes the
owned WAV and stops only the owned playback process. Cleanup was verified after
live tests. A broken connection can prevent confirmation of cleanup or stopping.

The temporary SSH master is independent of Play mode and remains reusable until
its idle expiry. If authentication fails later, disable/re-enable robot output
to request login again. Explicit disconnection is documented in the speaker guide.

## Validation evidence

| Check | Result and scope |
| --- | --- |
| Python suite | 73 tests passed during integration; no model/network needed for the unit suite |
| Ruff / C# formatting | Passed for the modified framework scope |
| Joint Check Unity harness | All 14 mappings, limits, transforms and calibration behavior passed using fake HTTP |
| Body/speaker Unity harness | Preparation, shared start, sparse body/mouth packets, limits, masks, pause/seek/resume, cancellation and failure disarm passed using fakes |
| Unified output control | Enable requests/reuses speaker login; login failure does not arm/send movement |
| Volume encoding | Mute/50%/100% PCM values, lead-in/crop duration and unchanged source samples passed |
| Full framework Unity harness | Legacy jobs, real model generation, audio/video/DSP playback, Puck provenance/reuse/speed, cancellation and teardown passed |
| Actual robot audio | SCP, preload cancellation, aplay launch/stop, offset playback, natural completion and cleanup passed |
| User physical check | Reported integrated robot playback worked nicely; no measured latency/readback was recorded |

The full framework check passed when run serially with background execution
explicit in the harness. Run Unity checks one at a time to avoid competing
editors/model work. A Unity Editor Search indexing exception appeared in batch
logs independently of the passing harness results.

From the repository root, with the documented development dependencies installed:

```sh
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python3 tests/commu_check/validate_unity.py
python3 tests/commu_check/validate_unity.py --body-playback
python3 scripts/validate_framework_unity.py
```

The Unity harnesses use isolated project copies. Leave `COMMU_LIVE_SPEAKER` unset
for offline checks. The explicit live-audio opt-in is:

```sh
COMMU_LIVE_SPEAKER=1 python3 tests/commu_check/validate_unity.py --body-playback
```

That opt-in plays audio on the actual robot, while body/mouth transport remains
fake. It does not measure physical synchronization. See [CONTRIBUTING](../CONTRIBUTING.md)
for prerequisites and pinned formatter commands.

Local reports are consolidated under
`outputs/emage_sentence/robot_speaker_validation_20261225/`, including the later
unified-control and volume checks. Outputs are ignored by Git. This wrap-up only
updates documentation and copies existing reports; it does not rerun model or
physical tests. The final slider-width-only edit received formatting/static
checks, without repeating the model tests.

## Remaining limits and accepted deferred detail

- The preview estimates commanded motion. The installed driver does not provide
  measured servo-position feedback.
- The `STARTED` marker means an `aplay` process was launched. It does not measure
  audible onset; SSH, device, HTTP and servo latency and clock drift remain
  unmeasured. The lead-in permits coordination but does not establish exact
  physical synchronization. `speakerStartAdjustment` can be calibrated later.
- Pause/disabling stops future body dispatch; an issued target can still finish.
  Mouth closure is attempted on normal pause. These controls are not an
  emergency stop, and delivery/cleanup can be uncertain after a connection loss.
- Lip motion is a simple amplitude envelope rather than phoneme-level lip sync.
- The earlier small startup fingertip-position discrepancy was accepted by the
  user. No new offset, geometry, torque or firmware tuning was applied for it.

The implementation and docs remain local worktree changes; no Git commit was
made as part of this wrap-up. Preserve unrelated Unity user layout/settings edits.
Historical benchmarks and investigation notes retain their original findings and
link forward to the current guides.
