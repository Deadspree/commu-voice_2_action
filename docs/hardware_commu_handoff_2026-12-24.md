# CommU hardware integration handoff — 2026-12-24

Latest overall state: [final project handoff — 2026-12-25](project_handoff_2026-12-25.md).

Subsequent integration: the speech scene now reuses the calibrated body transport.
See [body hardware playback](body_hardware_playback.md) for the current implementation.
Kokoro Puck is now the sentence scene's default voice; see
[Kokoro integration](kokoro_speech_motion.md). Audio can now play through Unity/Mac or the robot speaker as described below.
The subsequent [robot-speaker investigation](robot_speaker_investigation_2026-12-24.md)
initially stopped without deployment. The later
[project-side speaker integration](robot_speaker_playback.md) uses existing
SSH/SCP/aplay and installs no robot code.
The outcome/history below describes the earlier Joint Check work.

This records the outcome of the robot-control discussion and implementation.
The saved scene and source files were checked against this summary on 2026-12-24.
User-reported physical observations are distinguished from source inspection and
offline tests. No SSH password is stored here.

## Current outcome and accepted scope

- A standalone Python joint-control script and a Unity simulation/hardware
  comparison scene are implemented.
- Arm and eye side assignments have been corrected following the user's physical
  comparison. The original manual-based side mapping was wrong for this robot.
- The user reported that hardware speed scale **0.5** matches the Unity movement
  speed well. All 14 scales are now persisted as **0.5 in the saved scene**.
- A minor startup-pose difference remains: from the front, the real fingertips
  sit farther inward/closer to the torso, immediately when startup motion ends.
  Its exact cause is unconfirmed. The user accepted this as good enough; no
  further offset, mesh or torque tuning was requested.
- At the time of this earlier Joint Check work, the EMAGE scene was not connected
  to physical playback. It now supports calibrated body output as linked above;
  robot-speaker output was subsequently added through existing SSH/aplay as linked above.

## Locations and connection

The actual working repository is:

```text
/Users/lequangminh/Documents/Works/commu-voice_2_action
```

An earlier chat workspace pointed to
`/Users/lequangminh/Documents/ChatGPT/commu-voice_2_action`, which contained no
application source. Use the working repository above.

The supplied lab SDK/manual is outside the repository:

```text
/Users/lequangminh/Works/Lab/commu/
```

Relevant references include `CUMClient.py`, `resources/sample.yml`, gesture
files, `target/robot/commu.html`, `target/manual/cumclient.html`, and
`target/tutorial/cumclient.html`. These were treated as technical reference
material, not instructions to execute their examples.

The inspected physical robot identifies as **commu-094**:

```text
SSH:       root@10.0.1.243
HTTP base: http://10.0.1.243:11920
POST:      http://10.0.1.243:11920/post
WebSocket: ws://10.0.1.243:11920/command
```

Scripts run on the Mac. SSH need not stay open for HTTP control. The controller
was already running independently of SSH. Its working directory is:

```text
/home/root/CommU/server/WebSocketCommUManager
```

The Java controller runs `WebSocketCommUManager.jar`. Its selected configuration
is `resource/CommU.yml`, with servo type `4` (Edison Seion) and:

```yaml
joint: joint/joint.commu-Edison-Seion.config
torque: 0
```

The selected joint file is the equivalent of the manual's `joint.default`:

```text
/home/root/CommU/server/WebSocketCommUManager/resource/joint/joint.commu-Edison-Seion.config
```

An installation/archive also exists under `commuSetupFiles-all`; the inspected
running installation is `/home/root/CommU/...` above.

## Existing speech-to-motion architecture

The current application accepts text or WAV, prepares speech audio, generates
EMAGE body motion and optional Audio2Face/legacy facial motion, retargets them,
and publishes a validated `robot_clip.json` plus `speech.wav`. The clip contains
14 robot angles per frame at 30 Hz. Unity uses its audio DSP clock to select
frames and synchronize playback.

Main integration points:

- [`export.py`](../commu_motion/src/export.py): joins/validates channels and
  publishes `robot_clip.json` and the completed `result.json`.
- [`SynchronizedPlayback.cs`](../simulation/unity/commu/Assets/CommU/SpeechMotion/src/SynchronizedPlayback.cs):
  audio timing, playback, pause/replay/seek and starting-pose transition.
- [`DirectIkComparison.cs`](../simulation/unity/commu/Assets/CommU/SpeechMotion/src/DirectIkComparison.cs):
  applies arms-only/head-exclusion filters and sends poses to the preview.
- [`speech_motion.md`](architecture/speech_motion.md): full ownership overview.

Both the Joint Check and EMAGE scenes instantiate the same
`Assets/CommU/CommU.prefab` and use `CS_TestRotateBones`, with separate runtime
instances. Their input conventions differ: EMAGE applies already-retargeted
Unity angles; Joint Check converts hardware angles using calibration.

A future real-robot speech adapter should reuse the completed clip/timeline,
invert the calibrated hardware-to-Unity mapping, enforce hardware bounds and
command-speed caps, and coordinate playback/cancellation. This integration has
not been implemented. No changes were made to EMAGE numerical behavior or its
global joint limits during this work.

## Implemented files and usage

### Python checker

[`tests/commu_check/move_joint.py`](../tests/commu_check/move_joint.py) uses the
Python standard library (`urllib`), with validation, a five-second timeout and
no automatic retry. It sends the SDK's `MoveInfo` or `MoveMultiInfo` JSON shapes.

From the repository root:

```sh
# One absolute hardware target, not an increment.
python3 tests/commu_check/move_joint.py 6 2 --speed 5

# All 14 configured startup angles.
python3 tests/commu_check/move_joint.py --rest --speed 5

# All 14 absolute hardware angles = 0.
python3 tests/commu_check/move_joint.py --zero --speed 5
```

`--rest` means **controller-configured startup pose**, not homing, torque-off,
or a proven mechanically relaxed pose. Startup arm pitch is -90 degrees; all-zero
is a different pose. The Python `--speed` is the **raw controller parameter**;
the script does not load Unity's 0.5 calibration.

### Unity joint comparison

Open `simulation/unity/commu`, then **CommU → Hardware → Open Joint Check** and
press **Play**. The saved scene is:

```text
simulation/unity/commu/Assets/Scenes/CommUJointCheck.unity
```

The implementation lives under `Assets/CommU/JointCheck/`:

| File | Responsibility |
| --- | --- |
| `Runtime/CommUJointProfile.cs` | Hardware bounds, mapping, offsets, speed scale and shared test range |
| `Runtime/CommUJointCheck.cs` | Isolated preview state, interpolation, explicit commands and observations |
| `Runtime/CommUJointCheckPanel.cs` | Joint selection, target/step/speed controls and calibration UI |
| `Runtime/CommUJointTransport.cs` | HTTP transport, JSON command shapes, timeouts and error handling |
| `Editor/CommUJointCheckSetup.cs` | Scene creation/opening and development HTTP configuration |

Behavior:

- Hardware output starts disabled. Opening the scene, enabling output, selecting
  a joint, editing a slider, or applying calibration does not send a movement.
- Explicit Send buttons issue one command. Selected-joint sends affect one
  hardware ID; zero/startup buttons command all 14.
- Front and side cameras show the commanded preview, not live physical feedback.
- **Disable robot idle motion** explicitly sends `idle_off`. Other applications,
  speech or gestures must be stopped separately.
- There are no automatic sweeps, periodic movement sends or automatic retries.
  One request/preview movement is allowed at a time. This is not proof that the
  physical robot has finished moving.
- Transport errors disable hardware output. Disabling output or exiting Play
  does not physically stop a target already issued.
- Match/mismatch buttons append observation JSONL to
  `Application.persistentDataPath/CommUJointCheck/checks.jsonl`. This is an
  observation log, not an automatically loaded calibration file.

See the [operating guide](../tests/commu_check/README.md) for detailed controls.

## Saved mapping, bounds and calibration

The following table was generated from the current saved scene. Bounds and
command-speed caps originate from the robot's selected joint profile; they are
configured controller limits, not independently measured mechanical ratings.
All angles are degrees. Caps apply to the **sent speed parameter**.

| HW ID | Joint | Unity index | HW bounds (deg) | Command speed cap | Startup (deg) | Direction | Offset (deg) |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Waist pitch | 0 | -15 to 15 | 30 | 0 | -1 | 0 |
| 1 | Waist yaw | 1 | -67 to 67 | 30 | 0 | -1 | 0 |
| 2 | Right shoulder pitch | 2 | -100 to 100 | 100 | -90 | -1 | 90 |
| 3 | Right shoulder roll | 3 | -45 to 30 | 100 | 0 | 1 | 5 |
| 4 | Left shoulder pitch | 4 | -100 to 100 | 100 | -90 | -1 | 90 |
| 5 | Left shoulder roll | 5 | -30 to 45 | 100 | 0 | 1 | -5 |
| 6 | Head pitch | 6 | -20 to 25 | 50 | 0 | -1 | 0 |
| 7 | Head roll | 8 | -15 to 15 | 50 | 0 | -1 | 0 |
| 8 | Head yaw | 7 | -85 to 85 | 50 | 0 | 1 | 0 |
| 9 | Eyes pitch | 9 | -22 to 22 | 50 | 0 | -1 | 0 |
| 10 | Right eye yaw | 10 | -35 to 20 | 100 | 0 | 1 | 0 |
| 11 | Left eye yaw | 11 | -20 to 35 | 100 | 0 | 1 | 0 |
| 12 | Eyelid | 12 | -3 to 25 | 50 | 1 | 1 | 0 |
| 13 | Mouth | 13 | 0 to 50 | 50 | 0 | 1 | 0 |

**Every saved `hardwareSpeedScale` is 0.5.** Mapping is:

```text
Unity angle = (hardware angle + offset) × direction
robot speed parameter = desired Unity speed × hardwareSpeedScale
```

Important conventions and corrections:

- Final arm/eye assignment: **2/3 right arm, 4/5 left arm, 10 right eye,
  11 left eye**. The original opposite assignment from the manual was corrected
  in both scene data and `CreateDefaults`, labels and tests.
- Hardware IDs are sent unchanged to the real robot. Unity indices identify
  preview channels only.
- The existing Unity torso enum labels are misleading: Unity index 0 is called
  `BodyYaw` but actually drives `Body_C` X/pitch; index 1 is called `BodyPitch`
  but drives Y/yaw. Mapping follows actual applied axes. Hardware head roll 7
  maps to Unity 8; hardware head yaw 8 maps to Unity 7.
- Hardware shoulder pitch -90 maps to Unity pitch 0. Hardware roll startup 0
  maps to Unity right roll +5 and left roll -5 in the saved scene.
- Target validation uses the intersection of hardware bounds and the mapped
  existing Unity limits. Some configured hardware endpoints cannot be tested
  through this scene without exceeding the preview's existing bounds.

### Persistence and rebuilding

**Apply scale** and **Apply preview mapping** change the current Play session
only. Persistence is in the scene's serialized `joints` entries. To keep a new
value, stop Play, edit the appropriate Inspector entry and save the scene.

All 14 scene scales were explicitly saved to 0.5 after the user confirmed the
result. The C# field initializer/new-profile default remains **1**. Rebuilding
the scene from scratch with `CommUJointCheckSetup.Build()` can therefore lose
saved speed calibration. The normal Open menu opens the existing scene.

### Reverted roll-direction experiment

A temporary attempt changed both shoulder-roll directions to -1, adjusted
offset signs, and added scene-specific roll limits plus an external-pose bounds
overload. **The user requested a full reversal of that experiment, and it was
reverted.** The current shoulder-roll directions are +1. There is no
`useHardwarePreviewLimits` configuration or custom-bounds overload in the current
implementation. The shared controller uses its original `ApplyExternalPose(float[])`
path. Do not mistake temporary files or older chat suggestions for current code.

The later left/right arm/eye reassignment is a separate correction and **is**
present in the current implementation.

## Why the 0.5 speed calibration works

The user observed that the real robot moved faster while the movement itself
matched. Source inspection found this conversion in the robot's `Servo.java`:

```text
time value = int(abs(target - current) / speed / 10 × 500)
```

Futaba's documented Goal Time unit is 10 ms. Under that protocol convention,
the source requests approximately half of `angle difference / speed`, making
movement roughly twice as fast as Unity's constant-speed assumption. Sending
half the speed parameter doubles the requested duration.

This was a prediction from controller source and protocol, then the user
reported that **0.5 works well physically**. It is not a certified timing
benchmark for every load, distance or servo model. The server/JAR was not changed.

For later measurement, use:

```text
new scale = old scale × real travel time / Unity travel time
```

Measure visible movement start-to-stop, separately from network/start delay.
Per-joint scales affect selected moves and multi-joint startup/zero commands.
The sent parameter is checked against each hardware cap after scaling; it is
rejected if invalid, not silently clipped. EMAGE clip timing remains unchanged.

Source: [Futaba RS405CB/RS406CB manual, Goal Time section](https://d21xsz2za2b5mz.cloudfront.net/5916/2917/7979/RS405CB_RS406CB_EN_100.pdf#page=32).
The installed servo model was not independently confirmed from this document.

## HTTP fix

Unity initially blocked the robot's plain HTTP endpoint with “Insecure connection
not allowed.” This was fixed with:

```text
ProjectSettings/ProjectSettings.asset: insecureHttpOption: 1
PlayerSettings.insecureHttpOption = InsecureHttpOption.DevelopmentOnly
```

The scene's Build/Open menu applies DevelopmentOnly if the Editor is currently
NotAllowed. Synchronous `SendWebRequest()` failures now reach the error callback
and disarm hardware output rather than escaping without updating state.
If the error recurs, stop Play, reopen the scene through the CommU Hardware menu,
then restart Play. No certificate-validation bypass was added.

## Actual angle readback and torque behavior

SSH source inspection established that the active driver does not currently
expose measured servo positions:

- `Servo.getCurrentAngle(id)` returns a `current[]` value assigned from the
  commanded target, not a physical measurement or continuously updated pose.
- `Servo.readAngle(...)` is marked unimplemented. It can construct a query,
  but the receive/parse path is commented out.
- Active `EdisonSeionServo.serialInit()` opens `/dev/ttyMFD1` through
  `FileOutputStream`; the active driver has no implemented reply-reading path.
- The inspected HTTP/command parser exposes movement/idle/cancellation commands,
  not a measured-angle query.

Actual readback would require checking the physical return path and implementing
reply handling or finding a verified existing diagnostic. No direct serial-bus
probe, competing controller, JAR/source deployment or service restart was done.

The robot configuration has `torque: 0`. `YamlLoader` passes this through
`Synchy` to `Servo.setTorqueMode(0)`, selecting automatic torque release.
The servo loop can turn a joint off once its **controller-estimated finish time
plus three seconds** has passed. The arms could settle after release; Unity
continues to hold a mathematical pose. This is not equivalent to three seconds
after the visually observed physical finish time.

No torque setting was changed. This behavior did not establish the cause of the
reported fingertip gap because the user sees it immediately at movement finish.

## Deferred startup fingertip discrepancy

Latest user observations:

- The real hands sit farther inward/closer to the torso **from the front**.
- The discrepancy is visible **immediately** when startup motion finishes.
- The user accepted the current result; it is a minor detail, not an active fix.

What inspection established:

- The prefab has unit scales, and Joint Check applies no EMAGE IK/posture correction.
- Speed calibration changes interpolation/command duration, not final target angles.
- The model's shoulder-to-hand reference vector is approximately
  `(±1.53253, -4.38327, 0.04293)` in model units. It implies about 19 degrees of
  outward geometric flare at zero roll. This is a model marker/reference vector,
  not a measured real-robot angle. The visible mesh also contains an outward arm shape.
- Shoulder pivots in the prefab are approximately `(±2.3, 3.4, 0)` relative to
  the torso. These dimensions have not been calibrated against this physical unit.
- At the upright startup configuration, shoulder pitch does not alter the
  model's front-view lateral hand coordinate; shoulder roll and geometry do.

Remaining possibilities are a mechanical/model zero-angle difference, shoulder
spacing or arm/hand geometry, and viewing/projection differences. Delayed torque
release is less likely to explain an immediate discrepancy. Exact cause was
**not confirmed**, and no offset/geometry correction was applied after this
investigation. A straight-on real-robot photo or measurements at a few known
poses would distinguish angular bias from geometry. Changing a marker alone
would not change the visible mesh.

There was a brief correction/confusion about “0” in the discussion. Treat the
saved scene table above as the current persisted calibration; do not infer that
all saved preview offsets were zeroed.

## Validation and worktree status

The last implementation checks passed:

- **60 Python tests**, plus repository Ruff lint/format checks.
- C# formatting checks with the pinned clang-format version.
- Actual Unity 6000.5.5f1 compilation/Play mode in an isolated temporary project,
  with injected fake HTTP. Checks cover all 14 mappings, real preview transforms,
  opposite-side isolation, direction/offset application, speed calibration,
  command caps/payloads, startup/zero poses, invalid inputs, overlap and failures.

Reproduce the isolated scene check with:

```sh
python3 tests/commu_check/validate_unity.py
```

Its harness is [`tests/unity/CommUJointCheckValidation.cs`](../tests/unity/CommUJointCheckValidation.cs).
The user performed the physical movement comparisons. Assistant tools only read
the remote robot and edited/tested local code; they did not send movement/torque
commands or change/restart the robot controller.

Temporary validation artifacts/tools were under `/tmp/commu-joint-check-work/`.
Those are disposable, not runtime dependencies. A temporary Python 3.12 quality
environment reused the existing `.venv-emage` packages through a `.pth` file;
the main project/model environments were not modified. Pinned tools are also
described in [CONTRIBUTING.md](../CONTRIBUTING.md).

No Git commit was made during this discussion. New scene/checker/test files are
present locally and may still be untracked. Unity-generated `.csproj` and user
layout/settings files also have worktree changes; preserve unrelated user work.
