# Speech-driven body playback on CommU

Open **CommU → EMAGE → Open Sentence to Motion**, then press **Play**. The scene
starts with hardware output disabled and facial generation unchecked. Generate
from a sentence/WAV or choose **Load example** to load the Kokoro Puck body greeting.
Speech plays through Mac/Unity with robot output disabled. **Enable robot output**
also connects the speaker and adds calibrated mouth motion on joint 13. If SSH
login is needed, Terminal opens automatically; complete login before Play. See
[robot speaker playback](robot_speaker_playback.md) for authentication and timing
limits. The body plan described below still contains only the nine body joints.

To play on the real robot, stop other command senders, select **Enable robot
output**, then **Play** or **Generate & Play**. Enabling output itself sends
nothing. Playback validates the whole clip, sends `idle_off`, moves the nine body
joints to the playback pose, then starts speech and motion on Unity's audio DSP
clock. The first-pose wait allows travel from either hardware endpoint because
the robot has no measured-position readback. Preparation uses the existing
per-joint playback speeds (45°/s torso, 90°/s arms, 30°/s head), capped by the
calibrated hardware limits. With the saved profile, this usually allows about
three to four seconds for preparation. Speech starts after this transition.

In body-only mode, hardware IDs **0–8** receive movement commands: torso, both arms and head.
Eyes, eyelids and mouth are excluded from the body plan. Speaker mode can add
audio-driven mouth commands separately. Hardware mode suppresses facial generation,
rendered-face loading and facial preview motion, including when loading an older
14-channel clip. The existing facial tools remain available for preview-only use.

**Pause** stops speech and future body dispatch. **Disable robot output** also
disarms output. An already issued target can still finish: direct `move_multi`
commands have no verified servo-stop operation. These buttons are not an emergency
stop. There is no automatic return-to-zero, torque change, movement on teardown,
or automatic retry. Seek changes the paused preview; the next Play transitions
the hardware to that position before resuming speech. Head exclusion can be changed
after pausing and waiting for the issued movement to settle.

## Calibration and clip validation

Both Joint Check and Speech Motion reference:

```text
Assets/CommU/Hardware/Config/Commu094.asset
```

The asset is copied exactly from the previously saved Joint Check calibration:
all 14 joint mappings, directions, offsets, bounds, startup poses and **0.5 speed
scales** are preserved. Joint Check's Play-mode adjustments operate on a copy.
To persist changes, stop Play and edit the shared asset's Joints entries. Legacy
scene-local joint arrays are retained for compatibility; the assigned asset takes
precedence. Rebuilding either scene uses the shared asset.

The adapter inverts the calibrated mapping:

```text
hardware angle = Unity angle / direction − offset
robot speed parameter = desired hardware degrees/second × hardwareSpeedScale
```

It uses actual channel mappings, including hardware head roll/yaw IDs 7/8 and
Unity channels 8/7. Server-internal gearing is not applied again.

Every body frame is checked against the mapped Unity/hardware range and scaled
command-speed cap before the first hardware request. Arms-only and head-exclusion
filters apply to both preview and hardware. Invalid clips are blocked with the
joint and timestamp, and hardware is disarmed. Original generated files are
preserved; playback does not clamp or stretch a clip to fit. Some older clips,
including the old Audio2Face example's body motion, exceed physical ranges.

## Dispatch and timing

Generation remains 30 Hz. The hardware adapter samples linear body poses into
100 ms segments and sends sparse `MoveMultiInfo` body commands, with at most one
HTTP request in flight. Segment speeds target the next endpoint using the saved
speed calibration. Constant segments send no movement request. Unity/audio run
on the existing DSP timeline; HTTP/controller/servo latency is not measured or
compensated. Physical synchronization remains approximate.

A response taking over 150 ms during streaming, or a scheduling delay over
150 ms, pauses playback and disarms hardware. Initial setup requests have a
five-second deadline. No catch-up queue or retry is created. After a delivery
failure, inspect the robot and explicitly enable output again once the in-flight
request and estimated movement have settled. HTTP success is delivery evidence,
not servo-position feedback. Other robot applications can still interfere;
`idle_off` only disables the controller's idle motion.

## Implementation and offline validation

Shared profile, command serialization, HTTP transport, clip planning and dispatch
live under `Assets/CommU/Hardware/Runtime/`. The moved Joint Check classes retain
their namespace and script GUIDs for compatibility. `JointCheck` retains its
testing UI; `SpeechMotion` owns generation, audio, preview and coordinated controls.
The body clip format remains compatible. Speech engine/session controls are
documented in [Kokoro speech integration](kokoro_speech_motion.md).

Run the two isolated Unity checks with fake HTTP:

```sh
python3 tests/commu_check/validate_unity.py
python3 tests/commu_check/validate_unity.py --body-playback
```

The body check exercises calibration, inverse mapping, frame bounds/speeds,
body-only packets, masks, deadlines, failures and continuous scene playback with
the existing upright example WAV, including startup, pause, seek, resume and
teardown. It does not connect to the real robot or repeat physical calibration.
