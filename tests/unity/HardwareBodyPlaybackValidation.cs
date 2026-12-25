// Copied into the isolated Unity project; every hardware request uses FakeTransport.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using CommU.Hardware;
using CommU.JointCheck;
using UnityEditor;
using UnityEngine;

public static class HardwareBodyPlaybackValidation
{
    private const string Key = "CommU.BodyPlayback.Validation";
    private static IEnumerator tests;
    private static double began;
    private static string phase = "initialization";
    private static string reportedPhase;
    private static string Root => Environment.GetEnvironmentVariable("COMMU_BODY_ROOT");
    private static string Output => Environment.GetEnvironmentVariable("COMMU_JOINT_CHECK_OUTPUT");

    private sealed class FakeTransport : ICommUJointTransport
    {
        public readonly List<string> Calls = new List<string>();
        public bool hold, fail;
        public IEnumerator Send(string endpoint, string json, Action<bool, string> completed)
        {
            Require(endpoint == "http://10.0.1.243:11920/post", "Wrong hardware URL.");
            Calls.Add(json);
            do
            {
                yield return null;
            } while (hold);
            completed(!fail, fail ? "MOCK failure" : "MOCK delivered");
        }
    }

    private sealed class FakeSpeaker : IRobotSpeakerPlayback
    {
        public bool Enabled { get; set; }
        public float Volume { get; set; } = 1;
        public bool Busy => false;
        public string Error { get; set; }
        public string Status => "MOCK robot speaker";
        public double StartDsp { get; private set; }
        public int preparations, schedules, logins;
        public bool failLogin;
        public bool hold, failPrepare, disposed;
        public float position;
        public IEnumerator Prepare(AudioClip clip, float offset)
        {
            preparations++;
            position = offset;
            Error = null;
            do
            {
                yield return null;
            } while (hold);
            if (failPrepare)
                Error = "MOCK transfer rejected";
        }
        public IEnumerator Schedule()
        {
            schedules++;
            StartDsp = AudioSettings.dspTime + .25;
            yield return null;
        }
        public void OpenLogin()
        {
            logins++;
            if (failLogin)
                throw new Exception("MOCK login failure");
        }
        public void Tick()
        {
        }
        public void Stop()
        {
        }
        public void Dispose()
        {
            disposed = true;
        }
    }

    [Serializable]
    private sealed class Pose
    {
        public int[] joints;
        public float[] angles, speeds;
        public string label;
    }

    public static void Run()
    {
        try
        {
            var player = EmageSentenceSetup.Build();
            player.projectRootOverride = Root;
            player.gameObject.SetActive(false);
            EditorApplication.ExecuteMenuItem("Window/General/Game");
            SessionState.SetBool(Key, true);
            EditorApplication.isPlaying = true;
        }
        catch (Exception error)
        {
            Finish(error);
        }
    }

    [InitializeOnLoadMethod]
    private static void Register() => EditorApplication.update += Tick;

    private static void Tick()
    {
        if (!SessionState.GetBool(Key, false) || !EditorApplication.isPlaying ||
            EditorApplication.isCompiling)
            return;
        try
        {
            if (began == 0)
            {
                began = EditorApplication.timeSinceStartup;
                var player = UnityEngine.Object.FindFirstObjectByType<EmageSentencePlayer>(
                    FindObjectsInactive.Include);
                tests = Tests(player);
            }
            Require(EditorApplication.timeSinceStartup - began < 120,
                    "Body playback validation timed out: " + phase);
            if (reportedPhase != phase)
            {
                Directory.CreateDirectory(Output);
                File.WriteAllText(Path.Combine(Output, "progress.txt"), phase);
                reportedPhase = phase;
            }
            if (!tests.MoveNext())
                Finish(null);
        }
        catch (Exception error)
        {
            Finish(error);
        }
    }

    private static IEnumerator Tests(EmageSentencePlayer player)
    {
        Application.runInBackground = true;
        var fake = new FakeTransport();
        var speaker = new FakeSpeaker();
        player.useRobotSpeaker = false;
        player.Initialize(fake, speaker);
        player.gameObject.SetActive(true);
        yield return null;
        Require(!player.HardwareEnabled && fake.Calls.Count == 0, "Startup sent robot traffic.");
        var asset = player.hardwareProfile;
        CheckVolumeEncoding(asset);
        var calibration = asset.CopyJoints();
        for (int id = 0; id < 14; id++)
        {
            Require(calibration[id].hardwareSpeedScale == .5f, "Saved speed calibration lost.");
            float test = calibration[id].startupAngle;
            Require(Mathf.Abs(calibration[id].ToHardware(calibration[id].ToUnity(test)) - test) <
                        .0001f,
                    "Mapping inverse lost direction/offset.");
        }
        calibration[2].offset = 0;
        Require(asset.joints[2].offset == 90, "Runtime edits changed calibration asset.");
        calibration = asset.CopyJoints();
        var audio = new float[16000];
        var quiet = new AudioMouthPlan(audio, 16000, calibration[13]);
        Require(quiet.Segment(null, 0, .1f) == null, "Silence moved the mouth.");
        for (int i = 0; i < audio.Length; i++)
            audio[i] = i % 2 == 0 ? .2f : -.2f;
        var mouth = new AudioMouthPlan(audio, 16000, calibration[13]);
        Require(mouth.Angle(0) == 0 && mouth.Angle(1) == 0, "Mouth endpoints must be closed.");
        Require(mouth.Angle(.4f) > 0 && mouth.Angle(.4f) <= 20,
                "Speech envelope did not open mouth within limits.");
        for (int i = 0; i < 10; i++)
        {
            float from = i * .1f, to = Mathf.Min(1, from + .1f);
            Require(Mathf.Abs(mouth.Angle(to) - mouth.Angle(from)) <= 5.001f,
                    "Mouth exceeded calibrated speed.");
            var move = mouth.Segment(null, from, to);
            if (move != null)
                Require(move.Joints.Length == 1 && move.Joints[0] == 13 &&
                            move.Speeds[0] <= 25.001f,
                        "Mouth touched another channel or exceeded raw speed.");
        }
        var shortAudio = new float[15333];
        for (int i = 0; i < shortAudio.Length; i++)
            shortAudio[i] = .2f;
        var fractional = new AudioMouthPlan(shortAudio, 16000, calibration[13]);
        Require(fractional.Angle(fractional.Duration) == 0 &&
                    fractional.Angle(.9f) / (fractional.Duration - .9f) <= 50.01f,
                "Fractional final audio segment exceeded closing speed or left mouth open.");
        audio[0] = float.NaN;
        Rejected(() => new AudioMouthPlan(audio, 16000, calibration[13]));
        var clip = MakeClip();
        var plan = new BodyMotionPlan(clip, calibration, false);
        var command = plan.Preparation(0, out float duration);
        Require(command.Joints.Length == 9 && command.Angles[2] == -90 && command.Angles[3] == -5,
                "Starting pose mapping lost saved arm offsets.");
        Require(
            duration >= 3 && duration < 3.1f && command.Speeds[0] == 22.5f &&
                command.Speeds[2] == 45 && command.Speeds[6] == 15,
            "Preparation must use calibrated body/arm/head playback speeds and worst-case travel time.");
        var capped = asset.CopyJoints();
        capped[2].hardwareSpeedScale = 2;
        var cappedPlan = new BodyMotionPlan(MakeClip(), capped, false);
        var cappedCommand = cappedPlan.Preparation(0, out float cappedDuration);
        Require(cappedCommand.Speeds[2] == 100 && cappedDuration >= 4,
                "Preparation speed exceeded a hardware cap or underestimated endpoint travel.");
        var segment = plan.Segment(0, .1f);
        Require(segment.Joints.Length == 2 && segment.Joints[0] == 0 && segment.Joints[1] == 8 &&
                    Mathf.Abs(segment.Speeds[0] - 5) < .001f &&
                    Mathf.Abs(segment.Angles[1] - .5f) < .001f,
                "Body segment speed or head yaw ID permutation wrong.");
        Require(plan.UnityPose(.1f)[13] == 0, "Facial channels leaked into the body plan.");
        clip.frames[5].angles[0] = 100;
        Rejected(() => new BodyMotionPlan(clip, calibration, false));
        clip = MakeClip();
        clip.frames[5].angles[0] = float.NaN;
        Rejected(() => new BodyMotionPlan(clip, calibration, false));
        clip = MakeClip();
        clip.frames[1].angles[0] = 10;
        Rejected(() => new BodyMotionPlan(clip, calibration, false));
        clip = MakeClip();
        clip.armsOnly = true;
        Require(new BodyMotionPlan(clip, calibration, false).UnityPose(.5f)[0] == 0,
                "Arms-only mask lost.");
        Require(new BodyMotionPlan(MakeClip(), calibration, true).UnityPose(.5f)[7] == 0,
                "Head exclusion lost.");

        // Drive the dispatcher with a deterministic clock, independently of the audio clock.
        double now = 0;
        var transport = new FakeTransport();
        var hardware = new HardwareBodyPlayback(player, asset.robotAddress, transport, () => now);
        Require(hardware.SetEnabled(true) && transport.Calls.Count == 0, "Arming moved hardware.");
        phase = "dispatcher preparation " + transport.Calls.Count;
        player.StartCoroutine(hardware.Prepare(plan, 0));
        while (transport.Calls.Count < 2 || hardware.Sending)
            yield return null;
        Require(hardware.Busy, "Startup movement settling was not tracked.");
        now = 20;
        hardware.Start(100, 0);
        hardware.Tick(99.99);
        Require(transport.Calls.Count == 2, "Body sent before shared DSP start.");
        hardware.Tick(100);
        Require(transport.Calls.Count == 3 && hardware.Sending, "First body command not sent.");
        hardware.Tick(100.01);
        Require(transport.Calls.Count == 3, "Overlapping command queued.");
        hardware.Pause();
        while (hardware.Sending)
            yield return null;
        now += 1;
        hardware.Tick(101);
        Require(transport.Calls.Count == 3, "Pause sent future body commands.");
        foreach (string payload in transport.Calls)
        {
            var pose = JsonUtility.FromJson<Pose>(payload);
            if (pose.label == "idle_off")
                continue;
            Require(pose.joints.Length <= 9, "Facial hardware received commands.");
            foreach (int id in pose.joints)
                Require(id >= 0 && id < 9, "Non-body hardware ID sent.");
        }
        phase = "dispatcher resume preparation";
        player.StartCoroutine(hardware.Prepare(plan, .2f));
        while (transport.Calls.Count < 4 || hardware.Sending)
            yield return null;
        now += 20;
        hardware.Start(200, .2f);
        hardware.Tick(201);
        Require(!hardware.Enabled && hardware.Error != null && transport.Calls.Count == 4,
                "Clock stall was replayed as a catch-up backlog.");
        Require(hardware.SetEnabled(true), "Explicit rearm failed.");
        phase = "dispatcher preparation " + transport.Calls.Count;
        player.StartCoroutine(hardware.Prepare(plan, 0));
        while (transport.Calls.Count < 6 || hardware.Sending)
            yield return null;
        now += 20;
        hardware.Start(300, 0);
        transport.hold = true;
        hardware.Tick(300);
        now += .2;
        hardware.Tick(300.02);
        Require(!hardware.Enabled && hardware.Error.Contains("deadline"),
                "Late response did not disarm.");
        Require(!hardware.SetEnabled(true), "Rearmed while delivery was uncertain.");
        int count = transport.Calls.Count;
        transport.hold = false;
        while (hardware.Sending)
            yield return null;
        now += 1;
        hardware.Tick(400);
        Require(transport.Calls.Count == count, "Late command was retried.");
        Require(hardware.SetEnabled(true), "Rearm after settled timeout failed.");
        transport.fail = true;
        phase = "dispatcher preparation " + transport.Calls.Count;
        player.StartCoroutine(hardware.Prepare(plan, 0));
        while (transport.Calls.Count == count || hardware.Sending)
            yield return null;
        Require(!hardware.Enabled && hardware.Error.Contains("failed"),
                "HTTP error did not disarm.");
        hardware.Dispose();

        phase = "scene WAV load";
        // Exercise the real scene coordinator, WAV loading, transition, DSP playback and seek.
        player.StartCoroutine(player.LoadJob(Path.Combine(Root, player.exampleJob), false));
        while (player.Busy)
            yield return null;
        Require(player.HasAudio && !player.HasFacialPreview, "Body demo did not load.");
        Require(player.SetHardwareEnabled(true) && fake.Calls.Count == 0,
                "Scene arming sent traffic.");
        phase = "scene replay";
        player.Replay();
        while (!player.IsPlaying)
        {
            Require(player.IsPreparing, "Hardware preparation failed: " + player.Status);
            yield return null;
        }
        phase = "scene audio advance";
        while (player.Position < .35f)
        {
            Require(player.IsPlaying,
                    "Scene playback stopped: " + player.Status + " / " + player.HardwareStatus);
            yield return null;
        }
        Require(fake.Calls.Count > 2, "Shared scene never dispatched body motion.");
        for (int id = 9; id < 14; id++)
            Require(player.Preview.RobotRig.controller.JointAngles[id] == 0,
                    "Scene applied facial motion.");
        player.Pause();
        float held = player.Position;
        count = fake.Calls.Count;
        while (player.HardwareBusy)
            yield return null;
        yield return null;
        Require(!player.IsPlaying && Mathf.Abs(player.Position - held) < .001f &&
                    fake.Calls.Count == count,
                "Pause failed to stop audio clock or dispatch.");
        player.Seek(.5f);
        Require(Mathf.Abs(player.Position - .5f) < .001f && fake.Calls.Count == count,
                "Seek moved hardware.");
        phase = "scene resume";
        player.Play();
        while (!player.IsPlaying)
        {
            Require(player.IsPreparing, "Resume failed: " + player.Status);
            yield return null;
        }
        phase = "resumed audio advance";
        while (player.Position < .65f)
        {
            Require(player.IsPlaying,
                    "Resumed playback stopped: " + player.Status + " / " + player.HardwareStatus);
            yield return null;
        }
        player.SetExcludeHeadMotion(true);
        Require(!player.excludeHeadMotion, "Head filter changed during hardware playback.");
        Require(player.SetHardwareEnabled(false),
                "Could not disable robot output during playback.");
        count = fake.Calls.Count;
        yield return null;
        Require(!player.IsPlaying && !player.HardwareEnabled && fake.Calls.Count == count,
                "Disable sent traffic or left playback running.");
        while (player.HardwareBusy)
            yield return null;
        player.SetHardwareEnabled(true);
        player.Replay();
        while (fake.Calls.Count == count)
            yield return null;
        player.Pause();
        count = fake.Calls.Count;
        while (player.HardwareBusy)
            yield return null;
        Require(!player.IsPlaying && !player.IsPreparing && fake.Calls.Count == count,
                "Cancelling startup allowed a later move/audio start.");
        player.SetHardwareEnabled(false);

        phase = "speaker preload cancellation";
        player.SetRobotVolume(.35f);
        Require(Mathf.Abs(speaker.Volume - .35f) < .001f,
                "Robot volume did not reach speaker service.");
        player.SetRobotSpeakerEnabled(true);
        speaker.failLogin = true;
        count = fake.Calls.Count;
        Require(!player.SetHardwareEnabled(true) && !player.HardwareEnabled &&
                    fake.Calls.Count == count,
                "Failed speaker connection armed hardware or sent commands.");
        speaker.failLogin = false;
        Require(player.SetHardwareEnabled(true) && speaker.logins == 2 && fake.Calls.Count == count,
                "Enable robot output did not connect the speaker without sending movement.");
        count = fake.Calls.Count;
        speaker.hold = true;
        player.Replay();
        while (speaker.preparations == 0)
            yield return null;
        Require(fake.Calls.Count == count && speaker.schedules == 0,
                "Body moved before speaker preload succeeded.");
        player.Pause();
        speaker.hold = false;
        yield return null;
        Require(!player.IsPreparing && speaker.schedules == 0 && fake.Calls.Count == count,
                "Cancelled preload scheduled later playback.");

        phase = "speaker shared start";
        player.Replay();
        while (!player.IsPlaying)
        {
            Require(player.IsPreparing, "Fake speaker start failed: " + player.Status);
            yield return null;
        }
        player.SetRobotVolume(.9f);
        Require(Mathf.Abs(player.RobotVolume - .35f) < .001f,
                "Volume changed during active playback.");
        Require(speaker.schedules == 1 && !player.GetComponent<AudioSource>().isPlaying,
                "Speaker mode duplicated speech on the Mac.");
        count = fake.Calls.Count;
        while (AudioSettings.dspTime < speaker.StartDsp - .01)
        {
            Require(fake.Calls.Count == count, "Body started during the silent speaker lead-in.");
            yield return null;
        }
        while (player.Position < .7f)
        {
            Require(player.IsPlaying, "Speaker/mouth playback stopped: " + player.Status);
            yield return null;
        }
        bool mouthMoved = false;
        foreach (string payload in fake.Calls)
        {
            var pose = JsonUtility.FromJson<Pose>(payload);
            if (pose.label == "idle_off")
                continue;
            for (int j = 0; j < pose.joints.Length; j++)
            {
                int id = pose.joints[j];
                Require(id < 9 || id == 13, "Speaker mode moved eyes or eyelids.");
                if (id == 13 && pose.angles[j] > .1f)
                    mouthMoved = true;
            }
        }
        Require(mouthMoved, "Audio did not drive automatic mouth motion.");
        player.Pause();
        while (player.HardwareBusy)
            yield return null;
        var closed = JsonUtility.FromJson<Pose>(fake.Calls[fake.Calls.Count - 1]);
        Require(closed.joints.Length == 1 && closed.joints[0] == 13 && closed.angles[0] == 0,
                "Pause did not close only the mouth.");
        count = fake.Calls.Count;
        player.Seek(1);
        Require(fake.Calls.Count == count, "Speaker seek moved hardware while paused.");
        phase = "speaker seek resume and failure";
        player.Play();
        while (!player.IsPlaying)
        {
            Require(player.IsPreparing, "Speaker resume failed: " + player.Status);
            yield return null;
        }
        Require(speaker.position == 1 && speaker.schedules == 2,
                "Speaker did not resume from seek position.");
        speaker.Error = "MOCK audio failure";
        yield return null;
        Require(!player.IsPlaying && !player.HardwareEnabled,
                "Audio failure did not stop/disarm body.");
        while (player.HardwareBusy)
            yield return null;
        phase = "speaker preload failure blocks body";
        Require(player.SetHardwareEnabled(true), "Speaker retry could not rearm.");
        speaker.failPrepare = true;
        count = fake.Calls.Count;
        player.Replay();
        while (player.IsPreparing)
            yield return null;
        Require(!player.IsPlaying && !player.HardwareEnabled && fake.Calls.Count == count,
                "Failed WAV transfer moved the body or fell back to Mac speech.");
        if (Environment.GetEnvironmentVariable("COMMU_LIVE_SPEAKER") == "1")
        {
            // Explicit opt-in: actual SSH/SCP/aplay only; body transport stays fake/disabled.
            phase = "live speaker transfer and cancellation";
            using (var real =
                       new RobotSpeakerPlayback(asset.robotAddress, asset.sshUser,
                                                asset.sshControlPath, asset.speakerStartAdjustment))
            {
                var recording = player.GetComponent<AudioSource>().clip;
                var prepare = real.Prepare(recording, 0);
                Require(prepare.MoveNext(),
                        "Live transfer did not enter asynchronous preparation.");
                real.Stop();
                (prepare as IDisposable)?.Dispose();
                while (real.Busy)
                {
                    real.Tick();
                    yield return null;
                }
                Require(real.Error == null, "Live preload cancellation failed: " + real.Error);
                prepare = real.Prepare(recording, 0);
                while (prepare.MoveNext())
                {
                    real.Tick();
                    yield return null;
                }
                Require(real.Error == null, "Live speaker preload failed: " + real.Error);
                var schedule = real.Schedule();
                while (schedule.MoveNext())
                {
                    real.Tick();
                    yield return null;
                }
                Require(real.Error == null, "Live speaker start failed: " + real.Error);
                while (AudioSettings.dspTime < real.StartDsp + 1)
                {
                    real.Tick();
                    Require(real.Error == null, real.Error);
                    yield return null;
                }
                real.Stop();
                while (real.Busy)
                {
                    real.Tick();
                    yield return null;
                }
                Require(real.Error == null, "Live speaker stop failed: " + real.Error);
                phase = "live speaker offset playback to completion";
                prepare = real.Prepare(recording, 1);
                while (prepare.MoveNext())
                {
                    real.Tick();
                    yield return null;
                }
                Require(real.Error == null, "Live offset preload failed: " + real.Error);
                schedule = real.Schedule();
                while (schedule.MoveNext())
                {
                    real.Tick();
                    yield return null;
                }
                Require(real.Error == null, "Live offset start failed: " + real.Error);
                while (!real.Completed)
                {
                    real.Tick();
                    Require(real.Error == null, real.Error);
                    yield return null;
                }
                File.WriteAllText(
                    Path.Combine(Output, "live_speaker.txt"),
                    "SSH/SCP/aplay preload cancellation, transfer, launch, stop, offset resume, and natural completion passed. " +
                        "No real body or mouth command was sent; acoustic onset was not measured.");
            }
        }
        count = fake.Calls.Count;
        UnityEngine.Object.Destroy(player.gameObject);
        yield return null;
        Require(fake.Calls.Count == count && speaker.disposed,
                "Teardown sent hardware movement or leaked speaker.");
    }

    private static void CheckVolumeEncoding(CommUHardwareProfile profile)
    {
        using (var speaker =
                   new RobotSpeakerPlayback(profile.robotAddress, profile.sshUser,
                                            profile.sshControlPath, profile.speakerStartAdjustment))
        {
            Require(speaker.Volume == 1, "Robot volume must default to 100%.");
            Rejected(() => speaker.Volume = float.NaN);
            Rejected(() => speaker.Volume = -1);
            Rejected(() => speaker.Volume = 1.1f);
        }
        var writer = typeof(RobotSpeakerPlayback)
                         .GetMethod("WriteWave", System.Reflection.BindingFlags.NonPublic |
                                                     System.Reflection.BindingFlags.Static);
        var original = new float[] { .25f, -1, .5f, 1 };
        var snapshot = (float[])original.Clone();
        string file = Path.Combine(Output, "volume-encoding.wav");
        Directory.CreateDirectory(Output);
        try
        {
            foreach (float gain in new[] { 0f, .5f, 1f })
            {
                writer.Invoke(null, new object[] { file, original, 1, 16000, gain });
                using (var bytes = new BinaryReader(File.OpenRead(file)))
                {
                    Require(bytes.BaseStream.Length == 44 + (9600 + 3) * 2,
                            "Volume changed WAV duration/cropping or lead-in.");
                    bytes.BaseStream.Position = 44;
                    for (int i = 0; i < 9600; i++)
                        Require(bytes.ReadInt16() == 0, "Lead-in is not silent.");
                    Require(bytes.ReadInt16() == Mathf.RoundToInt(-32767 * gain) &&
                                bytes.ReadInt16() == Mathf.RoundToInt(16383.5f * gain) &&
                                bytes.ReadInt16() == Mathf.RoundToInt(32767 * gain),
                            "Mute/half/full volume did not scale PCM correctly.");
                }
            }
            for (int i = 0; i < original.Length; i++)
                Require(original[i] == snapshot[i], "Volume modified source samples.");
        }
        finally
        {
            File.Delete(file);
        }
    }

    private static DirectIkClip MakeClip()
    {
        var frames = new DirectIkFrame[31];
        for (int f = 0; f < frames.Length; f++)
        {
            frames[f] = new DirectIkFrame { angles = new float[14] };
            frames[f].angles[0] = f / 3f;
            frames[f].angles[7] = f / 6f;
            frames[f].angles[13] = 10;
        }
        return new DirectIkClip { hz = 30, frames = frames };
    }

    private static void Rejected(Action action)
    {
        try
        {
            action();
        }
        catch (ArgumentException)
        {
            return;
        }
        throw new Exception("Invalid clip accepted.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new Exception(message);
    }

    private static void Finish(Exception error)
    {
        SessionState.SetBool(Key, false);
        Directory.CreateDirectory(Output);
        string result =
            error?.ToString() ??
            "BODY_PLAYBACK_OK: saved calibration, inverse mapping, nine-channel commands, full-clip limits/speeds, masks, shared DSP playback, startup/resume/seek/pause, deadlines, no backlog/retries, failure disarm, speaker volume PCM/mute/source preservation, preload/cancel, shared start, mouth limits, pause closure, seek/resume, audio failures and teardown; body transport fake; speaker fake unless live audio explicitly enabled.";
        File.WriteAllText(Path.Combine(Output, "result.txt"), result);
        if (error != null)
            Debug.LogException(error);
        else
            Debug.Log(result);
        EditorApplication.Exit(error == null ? 0 : 1);
    }
}
