# Speech through the CommU speaker

The speech-motion scene can copy its prepared WAV to the robot and play it with
its existing `aplay`. All implementation lives in this project. No robot helper,
controller change, service restart, or new authorized SSH key is required.

## Use it

1. Stop Unity Play mode, reopen **CommU → EMAGE → Open Sentence to Motion**, and
   enter Play mode.
2. With the robot ready and other command senders stopped, choose **Enable robot
   output**. This enables body motion, speaker audio and automatic mouth motion
   together. Hardware output still starts disabled.
3. If SSH authentication is needed, Terminal opens automatically. Complete the
   login there before pressing Play. Existing connections are reused; Unity never
   receives or saves the password. The login expires after ten minutes idle.
4. Choose **Load example** for the existing Kokoro Puck greeting, or generate a
   new sentence, then **Play**.

There is one robot-output control. No separate speaker toggle or login button is
needed. **Disable robot output** stops robot playback and returns subsequent
playback to Mac/Unity audio.

Playback first uploads the WAV, then moves the body to its playback pose. After
that preparation, the robot plays a short silent lead-in before the speech while
Unity starts the coordinated body/mouth timeline.

**Robot volume** sets the uploaded WAV level from **0% (mute) to 100%**. The default
100% preserves the original playback level. Set it while paused; it applies to
the next Play/Replay, including playback resumed after seeking. It changes only
the temporary upload, so saved recordings, speech timing, generated body motion
and audio-driven mouth motion stay unchanged. It does not adjust the robot's
system mixer or Mac/Unity preview volume. The slider shares the speaking-speed
slider's width and alignment. At 0%, the speaker is silent while body and mouth
motion still follow the original audio.

**Pause** stops the owned audio playback and future body dispatch, and attempts to
close the mouth after an in-flight command finishes. The last issued servo target
may still complete. **Replay** starts from the beginning. Seeking pauses playback;
the next Play uploads a WAV cropped to that position and prepares the corresponding
body pose before resuming. Audio/transfer failures stop coordinated playback and
require explicitly enabling hardware again. If the SSH login has expired,
disable and enable robot output to request authentication again. There is no
silent audio fallback.

The SSH login is independent of a Unity Play session. To close the default login
immediately on this Mac, use:

```sh
ssh -S /tmp/commu-speaker-$USER/root-10.0.1.243.sock -O exit root@10.0.1.243
```

## Mouth motion and calibration

`AudioMouthPlan` calculates a simple RMS speech envelope locally. It is automatic
mouth opening/closing, not phoneme recognition or facial remapping. It uses only
hardware joint 13, combined with the nine body channels in the same sparse HTTP
requests. Eyes and eyelids receive no commands from this playback path.

The plan uses a closed-mouth startup angle and opens by at most 20 degrees, capped
by the shared hardware/Unity range. Motion is limited to 50 degrees/second or the
calibration's lower effective speed. The saved 0.5 scale gives a maximum raw speed
parameter of 25. Silence and the clip endpoint close the mouth. Existing calibrated
body mapping, head permutation, offsets and speed scales are preserved.

Settings belong to `Assets/CommU/Hardware/Config/Commu094.asset`:

- `robotAddress`: existing HTTP controller address; its host is also used for SSH.
- `sshUser`: defaults to `root`.
- `sshControlPath`: normally blank. The default private socket path includes the
  local username, remote username and robot host. An override must belong to an
  SSH master for that same robot/user.
- `speakerStartAdjustment`: motion/preview timing adjustment in **seconds**, from
  -0.25 to +0.25. Positive values start motion later relative to the speaker;
  negative values start it earlier. The initial value is zero, not a measured
  latency calibration.

## Timing limits

The uploaded audio is mono PCM16 with a 0.6-second silent prefix. An SSH playback
connection reports readiness, waits for `GO`, launches `aplay`, and reports
`STARTED`. Unity timestamps receipt and compensates for its own frame-update
queue delay, then schedules body/mouth output after the prefix plus the configured
adjustment. This gives time to confirm startup before issuing streaming motion.

`STARTED` means the **aplay process was launched**, not that sound was measured at
the speaker. SSH return latency, audio-device startup latency, HTTP/servo latency
and clock drift remain unmeasured. Physical synchronization is approximate; the
silent prefix is scheduling headroom, not proof of exact acoustic alignment.
Measure onset on the physical robot before claiming exact synchronization.

## Resource ownership

The WAV is copied with SCP to a unique `/tmp/commu-speech-<id>.wav`. A single-use
SSH shell command runs the installed `aplay -q -D default` and watches for STOP or
EOF. It stops only its own playback PID and removes its WAV when the session ends.
The command is not saved as a program on the robot. SCP cancellation before that
shell starts triggers a separate cleanup attempt for the same generated pathname.
A lost connection can prevent confirmation of stop or temporary-file cleanup;
inspect the robot after such a failure.

Leaving Play mode cancels transfer/playback and disposes the owned local processes.
It does not disconnect the reusable SSH login. Authentication saves no password
or new private key in the project. No script, key, or controller file is installed
on the robot.

## Implementation and validation

- `Hardware/Runtime/RobotSpeakerPlayback.cs`: SSH login UI, WAV crop/padding,
  SCP, gated playback, cancellation and cleanup. `IRobotSpeakerPlayback` allows
  scene tests to inject fake audio transport.
- `Hardware/Runtime/AudioMouthPlan.cs`: calibrated audio-envelope mouth planning.
- `HardwareBodyPlayback.cs`: combines body and optional mouth commands and closes
  the mouth on normal pause.
- `SpeechMotion/src/SynchronizedPlayback.cs`: preloads audio before hardware
  preparation and starts the shared body/preview timeline after audio launch.

Run the normal isolated checks:

```sh
python3 tests/commu_check/validate_unity.py
python3 tests/commu_check/validate_unity.py --body-playback
python3 scripts/validate_framework_unity.py
```

All are offline with respect to robot commands. The extended body harness covers
mute/half/full PCM volume, unchanged source audio and timing, silence, mouth
bounds/speeds, unified enable/login and login failures, preloading and
cancellation, delayed shared start, Mac-audio suppression, mouth closure, seeking/resuming and audio-error disarm.

After establishing temporary SSH access, this explicit opt-in additionally tests
real WAV transfer, preload cancellation, playback, stop, offset playback and
natural completion:

```sh
COMMU_LIVE_SPEAKER=1 python3 tests/commu_check/validate_unity.py --body-playback
```

Body and mouth transports remain fake even in that test. A real audio-path test
passed on 2026-12-25, and subsequent inspection found no remaining `aplay` process
or temporary speech WAV. The user subsequently reported that integrated robot
playback worked nicely. This is qualitative confirmation; acoustic onset and
physical mouth/body synchronization were not instrumentally measured. See the [earlier investigation](robot_speaker_investigation_2026-12-24.md)
for the unavailable native `play_wav` command.

The final session record is [project handoff — 2026-12-25](project_handoff_2026-12-25.md).
Local validation reports are under
`outputs/emage_sentence/robot_speaker_validation_20261225/`; generated outputs
are ignored by Git and may be absent from another checkout.
