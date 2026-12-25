# Robot speaker investigation — 2026-12-24

Latest overall state: [final project handoff — 2026-12-25](project_handoff_2026-12-25.md).

## Current status

On 2026-12-25, the user authorized a project-side implementation using existing
SSH/SCP and `aplay`. It is documented in
[robot speaker playback](robot_speaker_playback.md). It installs no new robot code
or authorized key. The stopped-work notes below describe the earlier approach;
the native `play_wav` command is still unavailable.

## Earlier status: stopped at the user's request

Robot-speaker playback is **not implemented or enabled**. The user stopped this
work after inspection showed that the installed controller lacks the manual's
`play_wav` interface. The unfinished local speaker code was removed.

The working framework remains:

- Kokoro Puck (`am_puck`), American English, speed 1.0× by default.
- The generated WAV drives EMAGE and plays through Unity's/Mac's selected output.
- Optional physical body output uses the existing shared calibration and sends
  only hardware joints 0–8. Hardware output starts disabled.
- Facial remapping stays disabled for hardware playback. Neither robot-speaker
  output nor automatic mouth movement has been added.

See [Kokoro integration](kokoro_speech_motion.md) and
[body hardware playback](body_hardware_playback.md) for the supported controls.

## Manual versus installed controller

Reference manual:
`/Users/lequangminh/Works/Lab/commu/target/manual/cumclient.html`, section
`play_wav`.

It documents `commu.message.PlayWavInfo`, label `play_wav`, and `wavname` without
an extension. It describes WAV files under
`resource/public/wav/usbwav/`, transfer through UploadServer or USB, and automatic
lip-sync generation on first playback when its data is missing. The supplied
`CUMClient.py` itself does not implement that method.

The robot at `10.0.1.243` runs Java from
`/home/vstone/java/jdk1.8.0_40/bin/java`, with working directory:

```text
/home/root/CommU/server/WebSocketCommUManager
```

Read-only inspection checked both its `src/` tree and the actual
`WebSocketCommUManager.jar`:

- No `PlayWavInfo` class is present in the installed JAR or message source tree.
- No `play_wav` implementation was found in that source tree.
- Its audio player accepts queued `SayInfo` and `SynthesizeInfo`, rather than the
  documented external-WAV command. This is not a verified public WAV-upload API.
- No working UploadServer endpoint was established during this investigation.

Treat the manual's WAV playback and automatic lip-sync behavior as **unverified
for this installed controller**. Do not add a UI control that assumes they work.
The absence of this class does not establish that all other firmware versions
lack the documented feature.

## Timing findings

`src/commu/robot/player/AudioPlayer.java` broadcasts `saystart`, registers lip-sync
data, then launches `aplay`. Its `saystart` event therefore precedes the audio
process/device start; it is not a measured audible-start timestamp. The loop can
also wait 100 ms between queue checks. HTTP acceptance likewise does not prove
that speech has started.

Sending a local body-start command and a remote audio request together would not
establish simultaneous physical starts. The existing body integration uses the
Unity DSP clock and has unmeasured network/controller/servo latency, as documented
in the body playback guide. This investigation did not measure acoustic onset or
physical motion timing.

The robot has `/usr/bin/aplay`, Python **2.7.3**, and an **i686** environment. ALSA
lists a USB audio CODEC playback device. Its default output configuration routes
through `plugvssnd` and a mixer to that CODEC. The plugin's effect on automatic
mouth movement was **not verified**; no sound was played to test it.

A separate robot-side preloaded audio/body scheduler was considered, including
mouth motion derived from the WAV. It was not completed, tested, or deployed.
That would be a larger integration than calling the documented `play_wav` API.

## Cleanup and robot state after the 2026-12-24 investigation

- The temporary SSH connection was closed.
- No speaker helper was uploaded, no root authorized key was installed, and no
  controller source, JAR, configuration, or service was changed/restarted.
- A dedicated local SSH key pair was created while exploring access, then deleted
  after cancellation. No robot password was written to project files.
- The helper/key installation attempt was blocked by automatic approval review
  because it would grant persistent root access. The user stopped the work rather
  than approving that deployment; there is no pending installation.
- No audio, body-motion, mouth-motion, or torque command was sent during the
  initial 2026-12-24 investigation.

At that point, future speaker work needed a fresh implementation decision: first verify a
compatible controller's documented WAV interface, or explicitly choose a separate
robot-side integration. The subsequent authorization covers the project-side existing-tool approach,
not a firmware update or helper installation.

## Direct manual-command test — 2026-12-25

At the user's explicit request, the documented `play_wav` example was sent to
`http://10.0.1.243:11920/post`, using the SDK's supported HTTP transport. The payload
matched the manual's fields, including `@class: commu.message.PlayWavInfo`,
`label: play_wav`, `wavname: test`, room `sample_room`, client 0 and commu 0; only
its request ID was made unique.

The endpoint was reachable and returned HTTP 200, but its application response
was `commu.message.ParseResultInfo` with **`isSuccess: -1`** and message
**`Cannot serialize command=...`**, echoing that payload. HTTP 200 therefore did
not mean the playback instruction was accepted. The inspected handler emits this
message when command deserialization/processing throws; this was not a successful
playback or a reported missing-WAV error. Combined with the absent message class,
it supports the installed-controller/manual mismatch identified above.

Raw request, response and timestamp are saved locally at:

```text
outputs/emage_sentence/play_wav_manual_test_20261225/http_result.json
```

No WAV was uploaded and no file named `test.wav` was verified. This tests command
acceptance, not audible playback. No custom robot code, key, configuration, or
service change was installed for the test. The command may produce the robot
controller's normal request/error log entries.
