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
        player.Initialize(fake);
        player.gameObject.SetActive(true);
        yield return null;
        Require(!player.HardwareEnabled && fake.Calls.Count == 0, "Startup sent robot traffic.");
        var asset = player.hardwareProfile;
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
        UnityEngine.Object.Destroy(player.gameObject);
        yield return null;
        Require(fake.Calls.Count == count, "Teardown sent hardware movement.");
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
            "BODY_PLAYBACK_OK: saved calibration, inverse mapping, nine-channel commands, full-clip limits/speeds, masks, shared DSP playback, startup/resume/seek/pause, deadlines, no backlog/retries, failure disarm and teardown; fake transport only.";
        File.WriteAllText(Path.Combine(Output, "result.txt"), result);
        if (error != null)
            Debug.LogException(error);
        else
            Debug.Log(result);
        EditorApplication.Exit(error == null ? 0 : 1);
    }
}
