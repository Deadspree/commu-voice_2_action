// Isolated-project test harness; maintained in tests/unity in the working repository.
using System;
using System.Collections;
using System.IO;
using CommU.JointCheck;
using UnityEditor;
using UnityEngine;

public static class CommUJointCheckValidation
{
    private const string Key = "CommU.JointCheck.Validation";
    private static CommUJointCheck scene;
    private static FakeTransport fake;
    private static int stage;
    private static double began;
    private static double screenshotAt;
    private static string Output =>
        Environment.GetEnvironmentVariable("COMMU_JOINT_CHECK_OUTPUT") ??
        "/tmp/commu-joint-check-work/results";

    private sealed class FakeTransport : ICommUJointTransport
    {
        public int calls;
        public string json;
        public string endpoint;
        public bool succeed = true;
        public IEnumerator Send(string address, string payload, Action<bool, string> completed)
        {
            calls++;
            endpoint = address;
            json = payload;
            yield return null;
            completed(succeed, succeed ? "MOCK: HTTP delivered; no real request sent."
                                       : "MOCK timeout; delivery uncertain.");
        }
    }

    [Serializable]
    private sealed class Single
    {
        public int joint;
        public float angle;
        public float speed;
        public string label;
        public string topic;
        public string id;
        public string room;
    }

    [Serializable]
    private sealed class Pose
    {
        public int[] joints;
        public float[] angles;
        public float[] speeds;
        public string label;
    }

    public static void Run()
    {
        Directory.CreateDirectory(Output);
        try
        {
            PlayerSettings.insecureHttpOption = InsecureHttpOption.NotAllowed;
            var check = CommUJointCheckSetup.Build();
            Require(PlayerSettings.insecureHttpOption == InsecureHttpOption.DevelopmentOnly,
                    "Joint-check setup did not enable development HTTP.");
            check.gameObject.SetActive(false);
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

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new Exception(message);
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
        throw new Exception("Expected invalid command to be rejected.");
    }

    private static void Tick()
    {
        if (!SessionState.GetBool(Key, false) || !EditorApplication.isPlaying ||
            EditorApplication.isCompiling)
            return;
        try
        {
            if (began == 0)
                began = EditorApplication.timeSinceStartup;
            if (EditorApplication.timeSinceStartup - began > 60)
                throw new Exception("Joint-check validation timed out at stage " + stage);
            if (stage == 0)
            {
                scene = UnityEngine.Object.FindFirstObjectByType<CommUJointCheck>(
                    FindObjectsInactive.Include);
                Require(scene, "Joint-check scene component missing.");
                fake = new FakeTransport();
                scene.Initialize(fake);
                scene.gameObject.SetActive(true);
                Require(!scene.HardwareEnabled && fake.calls == 0,
                        "Initialization sent hardware traffic.");
                int[] mapping = { 0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 10, 11, 12, 13 };
                float[] minimum = { -15, -67, -100, -45, -100, -30, -20,
                                    -15, -85, -22,  -35, -20,  -3,  0 };
                float[] maximum = { 15, 67, 100, 30, 100, 45, 25, 15, 85, 22, 20, 35, 25, 50 };
                float[] caps = { 30, 30, 100, 100, 100, 100, 50, 50, 50, 50, 100, 100, 50, 50 };
                for (int i = 0; i < 14; i++)
                {
                    var joint = scene.joints[i];
                    Require(joint.hardwareId == i && joint.unityIndex == mapping[i],
                            "Wrong joint mapping.");
                    Require(joint.minimum == minimum[i] && joint.maximum == maximum[i] &&
                                joint.maximumSpeed == caps[i],
                            "Hardware snapshot changed.");
                    joint.Validate(joint.startupAngle, 5);
                    joint.Validate(0, 5);
                    Require(joint.TestRange.x <= joint.TestRange.y, "Empty shared test range.");
                    Rejected(() => joint.Validate(float.NaN, 5));
                    Rejected(() => joint.Validate(0, float.PositiveInfinity));
                    Rejected(() => joint.Validate(0, 0));
                    Rejected(() => joint.Validate(maximum[i] + 1, 5));
                }
                Rejected(() => scene.joints[8].Validate(20, 5));
                Require(CommUJointTransport.Endpoint("http://10.0.1.243:11920/") ==
                            "http://10.0.1.243:11920/post",
                        "Endpoint normalization wrong.");
                Require(CommUJointTransport.Endpoint("http://localhost:1234/post") ==
                            "http://localhost:1234/post",
                        "Duplicate /post.");
                Rejected(() => CommUJointTransport.Endpoint("file:///tmp/robot"));
                Require(scene.joints[2].jointName == "Right shoulder pitch" &&
                            scene.joints[3].jointName == "Right shoulder roll" &&
                            scene.joints[4].jointName == "Left shoulder pitch" &&
                            scene.joints[5].jointName == "Left shoulder roll" &&
                            scene.joints[10].jointName == "Right eye yaw" &&
                            scene.joints[11].jointName == "Left eye yaw",
                        "Arm/eye labels do not follow the corrected physical sides.");
                int[] bones = { 1, 1, 4, 4, 3, 3, 2, 2, 2, 6, 7, 6, 8, 5 };
                int[] axes = { 0, 1, 0, 2, 0, 2, 0, 2, 1, 0, 1, 1, 0, 0 };
                for (int i = 0; i < 14; i++)
                {
                    var joint = scene.joints[i];
                    float target =
                        Mathf.Clamp(joint.startupAngle + 2, joint.TestRange.x, joint.TestRange.y);
                    int opposite = i == 2 || i == 3   ? 3
                                   : i == 4 || i == 5 ? 4
                                   : i == 10          ? 6
                                   : i == 11          ? 7
                                                      : -1;
                    Quaternion oppositeBefore =
                        opposite >= 0 ? scene.Rig.controller.Bone[opposite].localRotation
                                      : Quaternion.identity;
                    Require(scene.SendJoint(i, target, 5), "Joint preview rejected hardware " + i);
                    scene.Tick(100);
                    var euler = scene.Rig.controller.Bone[bones[i]].localEulerAngles;
                    Require(Mathf.Abs(Mathf.DeltaAngle(euler[axes[i]], joint.ToUnity(target))) <
                                .01f,
                            "Wrong actual model transform for hardware " + i);
                    if (opposite >= 0)
                        Require(Quaternion.Angle(
                                    oppositeBefore,
                                    scene.Rig.controller.Bone[opposite].localRotation) < .001f,
                                "Moving one side changed the opposite arm/eye for hardware " + i);
                    if (i == 9 || i == 12)
                    {
                        int other = i == 9 ? 7 : 9;
                        Require(Mathf.Abs(Mathf.DeltaAngle(
                                    scene.Rig.controller.Bone[other].localEulerAngles.x,
                                    joint.ToUnity(target))) < .01f,
                                "Paired eye/eyelid was not updated.");
                    }
                    scene.SendPose(true, 5);
                    scene.Tick(100);
                }
                Require(scene.SendJoint(0, 5, 5), "Preview command failed.");
                scene.Tick(.5f);
                Require(Mathf.Abs(scene.Current(0) - 2.5f) < .001f, "Preview speed is wrong.");
                Require(Quaternion.Angle(scene.Rig.controller.Bone[1].localRotation,
                                         Quaternion.Euler(scene.joints[0].ToUnity(2.5f), 0, 0)) <
                            .01f,
                        "Torso mapped by misleading enum label instead of actual pitch axis.");
                scene.Tick(100);
                Require(fake.calls == 0, "Preview sent hardware traffic.");
                Require(scene.SendPose(false, 5), "Preview zero failed.");
                scene.Tick(100);
                Require(Mathf.Abs(scene.Rig.controller.JointAngles[4] + 90) < .001f,
                        "Prefab arm offset was lost.");
                scene.SetHardwareEnabled(true);
                Require(fake.calls == 0, "Enabling hardware sent commands.");
                Require(!scene.SetSpeedScale(6, 0) && !scene.SetSpeedScale(6, float.NaN),
                        "Invalid speed scale accepted.");
                Require(scene.SetSpeedScale(6, .5f), "Speed calibration was rejected.");
                Require(fake.calls == 0, "Speed calibration sent a movement.");
                Require(Mathf.Abs(scene.joints[6].CommandSpeed(5) - 2.5f) < .001f,
                        "Wrong calibrated hardware speed.");
                Rejected(() => scene.joints[6].Validate(0, 110));
                scene.joints[6].Validate(0, 90);
                Require(!scene.SendJoint(6, 100, 5), "Out-of-bounds command accepted.");
                Require(scene.SendJoint(6, 2, 5), "Hardware test command rejected.");
                scene.Tick(.1f);
                Require(Mathf.Abs(scene.Current(6) - .5f) < .001f,
                        "Hardware speed calibration changed Unity's desired speed.");
                Require(!scene.SetSpeedScale(6, .7f), "Calibration changed during movement.");
                Require(!scene.SendJoint(6, 3, 5), "Overlapping command was queued.");
                stage = 1;
                return;
            }
            scene.Tick(100);
            if (scene.Sending)
                return;
            if (stage == 1)
            {
                Require(fake.calls == 1, "Expected exactly one move request.");
                var move = JsonUtility.FromJson<Single>(fake.json);
                Require(move.joint == 6 && move.angle == 2 && move.speed == 2.5f &&
                            move.label == "move" && move.topic == "command" &&
                            !string.IsNullOrEmpty(move.id),
                        "Move JSON payload is incorrect.");
                Require(fake.json.Contains("\"@class\":\"commu.message.MoveInfo\""),
                        "Missing SDK message class.");
                Require(fake.endpoint == "http://10.0.1.243:11920/post", "Wrong destination.");
                Require(scene.SendPose(true, 5), "Startup command failed.");
                stage = 2;
                return;
            }
            if (stage == 2 || stage == 3)
            {
                Require(fake.calls == stage, "Unexpected pose request count.");
                var pose = JsonUtility.FromJson<Pose>(fake.json);
                Require(pose.label == "move_multi" && pose.joints.Length == 14 &&
                            pose.angles.Length == 14 && pose.speeds.Length == 14,
                        "Invalid pose payload.");
                for (int i = 0; i < 14; i++)
                    Require(pose.joints[i] == i &&
                                pose.speeds[i] == 5 * scene.joints[i].hardwareSpeedScale &&
                                pose.angles[i] == (stage == 2 ? scene.joints[i].startupAngle : 0),
                            "Wrong startup/zero angle.");
                if (stage == 2)
                    scene.SendPose(false, 5);
                else
                    scene.DisableIdle();
                stage++;
                return;
            }
            if (stage == 4)
            {
                Require(fake.calls == 4 && fake.json.Contains("\"label\":\"idle_off\""),
                        "Idle command incorrect.");
                fake.succeed = false;
                scene.SendJoint(6, 1, 5);
                stage = 5;
                return;
            }
            if (stage == 5)
            {
                Require(fake.calls == 5 && !scene.HardwareEnabled && !scene.IsMoving,
                        "Failure did not disable hardware/clear preview target.");
                scene.SendPose(true, 5);
                scene.Tick(100);
                Require(fake.calls == 5, "Failure retried or sent an unarmed command.");
                screenshotAt = EditorApplication.timeSinceStartup;
                stage = 6;
                return;
            }
            if (stage == 6)
            {
                if (ShaderUtil.anythingCompiling)
                {
                    screenshotAt = EditorApplication.timeSinceStartup;
                    return;
                }
                if (EditorApplication.timeSinceStartup - screenshotAt < 3)
                    return;
                ScreenCapture.CaptureScreenshot(Path.Combine(Output, "scene.png"));
                screenshotAt = EditorApplication.timeSinceStartup;
                stage = 7;
                return;
            }
            if (stage == 7 && EditorApplication.timeSinceStartup - screenshotAt > 1)
                Finish(null);
        }
        catch (Exception error)
        {
            Finish(error);
        }
    }

    private static void Finish(Exception error)
    {
        SessionState.SetBool(Key, false);
        string result =
            error == null
                ? "JOINT_CHECK_OK: all 14 mappings/bounds and preview transforms checked; per-joint hardware speed scaling preserves Unity timing, respects command caps, and applies to startup/zero/move payloads; invalid inputs/overlap rejected; failures disarm; no real transport used."
                : error.ToString();
        Directory.CreateDirectory(Output);
        File.WriteAllText(Path.Combine(Output, "result.txt"), result);
        if (error != null)
            Debug.LogException(error);
        else
            Debug.Log(result);
        EditorApplication.Exit(error == null ? 0 : 1);
    }
}
