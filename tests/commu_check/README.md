# Unity / real CommU joint comparison

For the full implementation/calibration history and current accepted state, see
the [2026-12-24 hardware handoff](../../docs/hardware_commu_handoff_2026-12-24.md).

Open `simulation/unity/commu`, choose **CommU → Hardware → Open Joint Check**, and
press **Play**. The saved scene is `Assets/Scenes/CommUJointCheck.unity`.
The speech-motion scene reuses this scene's calibration and transport for body
playback; see [body hardware playback](../../docs/body_hardware_playback.md).

The robot uses plain HTTP. This Unity project enables **Allow downloads over
HTTP → Allowed in Development Builds** (`PlayerSettings.insecureHttpOption =
DevelopmentOnly`). The joint-check menu applies this setting to the running
Editor when HTTP is blocked. If Unity reports "Insecure connection not allowed,"
stop Play, reopen **CommU → Hardware → Open Joint Check**, then press Play again.

The scene shows the same CommU prefab from the front and side. It begins in
**Preview only** mode; opening the scene, selecting a joint, changing an angle,
or enabling hardware sends no movement command. The displayed robot starts at
the configured hardware startup pose, transformed into Unity coordinates. This
does not establish the physical robot's current pose.

## Compare a joint

1. Keep the physical power control reachable and give the robot clear space.
   Stop other robot command senders.
2. Test the preview controls first. Select a **hardware ID**, enter an absolute
   angle, and choose **Apply selected to preview**. The step buttons and slider
   only edit the pending target. Speed defaults to 5 degrees/second.
3. Check the URL (`http://10.0.1.243:11920`), enable real robot commands, and use
   **Disable robot idle motion**. This explicitly sends `idle_off`; it does not
   stop other applications, gestures, or speech controllers.
4. Choose **Startup pose** or **All-zero pose** to command a common reference
   when the robot has clear space. These buttons move all 14 hardware joints.
   **Startup pose** matches `move_joint.py --rest`; **All-zero pose** matches
   `move_joint.py --zero`. The preview always shows a commanded estimate.
5. Select a joint, choose a small target change, and press **SEND SELECTED TO
   BOTH**. Only that hardware joint receives a movement command. Compare the
   part, direction, endpoint and approximate speed with both preview views.
6. If needed, change the preview direction/offset and choose **Apply preview
   mapping**. This updates only the model. Record a visual match/mismatch and
   notes. Session logs are written to the path shown in the panel.

An HTTP response confirms transport delivery, not actual servo position or
successful movement. Inspect the response body for controller errors. The preview
uses a constant-speed estimate and does not compensate for network latency,
servo acceleration or mechanical load. Startup/reference timing is especially
uncertain because no physical position feedback is read.

There are no automatic sweeps, retries, periodic movement sends, or movement on
scene shutdown. Disabling hardware prevents future sends; it does not stop a
movement already issued. A request failure disables hardware and marks position
unknown. Inspect the robot before enabling output again.

## Joint mapping and calibration

Hardware IDs retain the controller's numbering. Arm and eye side assignments
follow the physical comparison: IDs 2/3 drive the right arm, 4/5 the left arm,
10 the right eye, and 11 the left eye. These correct the opposite left/right
labels in the supplied `target/robot/commu.html` guide for this robot.
Bounds, speed caps and startup angles were read on 2026-12-24 from the controller
installation on `commu-094` (`10.0.1.243`):

```text
/home/root/CommU/server/WebSocketCommUManager/resource/CommU.yml
/home/root/CommU/server/WebSocketCommUManager/resource/joint/joint.commu-Edison-Seion.config
```

The configuration selects that joint profile. `Servo.loadJointFile` loads its
angle bounds, speed maxima, gear ratios, offsets and startup values. This scene
sends logical controller angles; the server applies its servo/gear conversion.
Do not apply those internal gear ratios a second time in the Unity preview.

| Hardware ID | Joint | Unity channel | Actual model axis |
| --- | --- | --- | --- |
| 0 | Waist pitch | 0 (`BodyYaw` label) | `Body_C` X |
| 1 | Waist yaw | 1 (`BodyPitch` label) | `Body_C` Y |
| 2 | Right shoulder pitch | 2 | `Arm_R_C` X |
| 3 | Right shoulder roll | 3 | `Arm_R_C` Z |
| 4 | Left shoulder pitch | 4 | `Arm_L_C` X |
| 5 | Left shoulder roll | 5 | `Arm_L_C` Z |
| 6 | Head pitch | 6 | `Face_C` X |
| 7 | Head roll | 8 | `Face_C` Z |
| 8 | Head yaw | 7 | `Face_C` Y |
| 9 | Eyes pitch | 9 | Both eyes X |
| 10 | Right eye yaw | 10 | `Eye_R_C` Y |
| 11 | Left eye yaw | 11 | `Eye_L_C` Y |
| 12 | Eyelid | 12 | Both eyelids X |
| 13 | Mouth | 13 | `Mouth_C` X |

The existing controller's torso enum names disagree with the Euler axes it
actually drives. The comparison maps by the actual axes; it does not rename or
change the shared controller. Some older manual examples also mislabel joint 0.

Default preview calibration uses the prefab's existing `JointInverse` and
`JointOffset` values, applied **after** selecting the proper Unity channel:

```text
Unity angle = (hardware angle + offset) × direction
```

These are initial calibration candidates, not verified physical measurements.
For example, the prefab's arm pitch offset maps a hardware startup angle of
−90° to a Unity arm angle of 0°. A zero *hardware* pose therefore need not have
all-zero Unity Euler angles.

The **shared test range** is the intersection of the hardware bounds and the
existing Unity channel bounds after calibration. Commands outside it are
rejected before transmission, so the model cannot silently stop at its own limit
while the robot moves farther. This scene does not certify the full hardware
travel range. Mapping edits can expose clamping of the currently displayed pose;
the panel reports that explicitly.

Live mapping and speed-scale edits last for the Play session. To preserve them,
stop Play and edit **Joints** in `Assets/CommU/Hardware/Config/Commu094.asset`.
Both scenes reference that asset. Hardware output is a runtime setting and always
starts disabled. Legacy scene-local arrays are fallback data for scenes without
a shared profile.

## Tune movement speed

**Desired deg/s** controls Unity's constant-speed preview. Each joint has a
separate **Robot speed scale**. The saved comparison scene has all 14 scales set
to **0.5**; new profiles created from code still default to `1`. Choose a joint, edit the scale and
click **Apply scale**. This only changes future commands and sends no movement.

```text
robot speed parameter = desired speed × hardwareSpeedScale
Unity preview speed = desired speed
```

The controller command cap is checked **after** scaling. A command above the cap
is rejected, rather than silently clipped. Zero/startup pose commands apply each
joint's own scale. Direction, angle offsets and target angles remain unchanged.
The standalone Python `move_joint.py --speed` continues to send the raw controller
speed parameter; it does not load Unity's calibration.

To calibrate a joint:

1. Establish the same reference angle on both robots and wait for physical motion
   to finish. The preview is not servo position feedback.
2. Choose a target comfortably inside the shared test range. A 10-degree movement
   at 5 desired degrees/second should take Unity 2 seconds, if the range allows it.
3. Send once. Measure the real robot's travel time from visible movement start
   to visible stop. Do not include the network/start delay.
4. Compute `new scale = old scale × real travel time / Unity travel time`.
   For a real travel time of 1 second versus Unity's 2 seconds at scale 1, use 0.5.
   This slows the real robot while preserving the intended Unity timeline.
5. Repeat at several distances and in both directions. If the movement starts
   later but takes the same time, that is latency rather than a speed-scale error.
   Wait for physical completion even if the preview has already finished.

To preserve a scale, stop Play and set that hardware joint's **Hardware Speed
Scale** in the shared profile asset, then save. Observations include the calibration
scale, desired speed and last issued robot speed parameter.

The inspected robot source computes the transmitted time value as
`int(abs(target-current) / speed / 10 * 500)`. Futaba's command protocol documents
Goal Time in 10-ms units ([RS405CB/RS406CB manual, Goal Time section](https://d21xsz2za2b5mz.cloudfront.net/5916/2917/7979/RS405CB_RS406CB_EN_100.pdf#page=32)).
Under that convention the source requests half the nominal `distance/speed`
duration, which can explain a roughly twofold real-robot speedup. This is a
source/protocol inference, not a measured timing result or confirmation of the
installed servo model. Calibrate against observed motion; the robot controller
code is unchanged.

## Validation without moving the robot

From the repository root:

```sh
python3 tests/commu_check/validate_unity.py
```

The runner copies the small Unity project to a temporary directory, compiles it,
builds the scene and exercises Play mode with an injected fake transport. It
checks all 14 profiles, real model transforms, direction/offset application,
speed interpolation, single/all-joint JSON, invalid targets, overlapping sends,
idle-off and failed requests. It writes a result, Unity log and screenshot to the
temporary directory printed by the runner. No model weights or robot connection
are required.

The body-playback harness also uses an injected fake speaker to verify audio
preload/cancellation, shared start, automatic mouth limits and pause/seek/error
handling. It sends no network traffic by default. Explicitly setting
`COMMU_LIVE_SPEAKER=1` adds a real SSH/SCP/aplay audio test after the fake checks;
body and mouth commands still use fake transport. See
[robot speaker playback](../../docs/robot_speaker_playback.md) for authentication.
