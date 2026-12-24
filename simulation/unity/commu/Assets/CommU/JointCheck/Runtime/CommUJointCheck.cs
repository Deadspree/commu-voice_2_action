using System;
using System.Collections;
using System.IO;
using CommU.Hardware;
using UnityEngine;

namespace CommU.JointCheck
{
/// <summary>Owns isolated preview state and explicit, single-shot hardware commands.</summary>
public sealed class CommUJointCheck : MonoBehaviour
{
    public GameObject robotPrefab;
    public string robotAddress = "http://10.0.1.243:11920";
    // Retained for old scenes and runtime calibration controls; saved profile takes precedence.
    [HideInInspector]
    public CommUJointProfile[] joints;
    public CommUHardwareProfile hardwareProfile;

    private MotionPriorRig rig;
    private Camera front;
    private Camera side;
    private CommUJointCheckPanel panel;
    private ICommUJointTransport transport;
    private readonly float[] current = new float[14];
    private readonly float[] targets = new float[14];
    private readonly float[] velocities = new float[14];
    private readonly float[] commandSpeeds = new float[14];
    private bool hardwareEnabled;
    private bool sending;
    private bool initialized;
    private int viewWidth;
    private int viewHeight;

    public bool HardwareEnabled => hardwareEnabled;
    public bool Sending => sending;
    public bool IsMoving { get; private set; }
    public bool Busy => sending || IsMoving;
    public string Status { get; private set; } = "Preview only. Real robot position is unknown.";
    public string LastResponse { get; private set; } = "No hardware requests sent.";
    public MotionPriorRig Rig => rig;
    public string LogPath =>
        Path.Combine(Application.persistentDataPath, "CommUJointCheck", "checks.jsonl");
    public float Current(int id) => current[id];
    public float Target(int id) => targets[id];

    public void Initialize(ICommUJointTransport replacement = null)
    {
        if (initialized)
            return;
        if (!robotPrefab)
            throw new InvalidOperationException("Assign the CommU prefab.");
        var robot = Instantiate(robotPrefab, Vector3.zero, Quaternion.Euler(0, 180, 0));
        robot.name = "Joint-check CommU (commanded preview)";
        rig = robot.AddComponent<MotionPriorRig>();
        rig.Setup();
        rig.controller.BeginExternalControl();
        // The shared controller's Start resets JointAngles. This scene owns all ticks;
        // disable its lifecycle and call ApplyExternalPose explicitly instead.
        rig.controller.enabled = false;
        if (hardwareProfile)
        {
            joints = hardwareProfile.CopyJoints();
            robotAddress = hardwareProfile.robotAddress;
        }
        else if (joints == null || joints.Length != 14)
            joints = CommUJointProfile.CreateDefaults(rig.controller);
        ValidateProfiles();
        for (int i = 0; i < 14; i++)
        {
            current[i] = targets[i] = joints[i].startupAngle;
            velocities[i] = 5;
        }
        transport = replacement ?? new CommUJointTransport();
        hardwareEnabled = false;
        var light = new GameObject("Joint-check light").AddComponent<Light>();
        light.transform.SetParent(transform, false);
        light.type = LightType.Directional;
        light.intensity = 1.2f;
        light.transform.rotation = Quaternion.Euler(45, 35, 0);
        RenderSettings.ambientLight = new Color(.65f, .65f, .65f);
        front = MakeCamera("Front view", new Vector3(0, 6.4f, -40));
        side = MakeCamera("Side view", new Vector3(40, 6.4f, 0));
        panel = new CommUJointCheckPanel(this);
        initialized = true;
        ApplyPreview();
        ConfigureViews();
    }

    private Camera MakeCamera(string title, Vector3 position)
    {
        var camera = new GameObject(title).AddComponent<Camera>();
        camera.transform.SetParent(transform, false);
        camera.transform.position = position;
        camera.transform.LookAt(new Vector3(0, 6.4f, 0));
        camera.orthographic = true;
        camera.orthographicSize = 7.4f;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(.92f, .94f, .96f);
        return camera;
    }

    public void ValidateProfiles()
    {
        if (joints == null || joints.Length != 14)
            throw new InvalidOperationException("Exactly 14 hardware joint mappings are required.");
        var seen = new bool[14];
        for (int i = 0; i < joints.Length; i++)
        {
            if (joints[i] == null || joints[i].hardwareId != i)
                throw new InvalidOperationException("Profiles must be ordered by hardware ID.");
            joints[i].ValidateMapping();
            int index = joints[i].unityIndex;
            if (seen[index])
                throw new InvalidOperationException("Each Unity channel must be mapped once.");
            seen[index] = true;
        }
    }

    public void SetHardwareEnabled(bool value)
    {
        hardwareEnabled = value;
        Status = value
                     ? "Hardware enabled. Only Send buttons issue commands; position is unmeasured."
                     : "Hardware disabled. No future commands; an issued movement can continue.";
    }

    public bool SendJoint(int id, float angle, float speed)
    {
        if (Busy)
            return Fail("Wait for the current request/preview movement to finish.");
        try
        {
            ValidateProfiles();
            if (id < 0 || id >= 14)
                throw new ArgumentOutOfRangeException(nameof(id));
            joints[id].Validate(angle, speed);
            float commandSpeed = joints[id].CommandSpeed(speed);
            string endpoint = hardwareEnabled ? CommUJointTransport.Endpoint(robotAddress) : null;
            targets[id] = angle;
            velocities[id] = speed;
            commandSpeeds[id] = commandSpeed;
            Status =
                $"Hardware {id}: target {angle:F1}, desired speed {speed:F1}; robot command {commandSpeed:F2}.";
            return Submit(endpoint, CommUJointCommands.Single(id, angle, commandSpeed));
        }
        catch (Exception error)
        {
            return Fail(error.Message);
        }
    }

    public bool SendPose(bool startup, float speed)
    {
        if (Busy)
            return Fail("Wait for the current request/preview movement to finish.");
        try
        {
            ValidateProfiles();
            var angles = new float[14];
            var speeds = new float[14];
            for (int i = 0; i < angles.Length; i++)
            {
                angles[i] = startup ? joints[i].startupAngle : 0;
                joints[i].Validate(angles[i], speed);
                speeds[i] = joints[i].CommandSpeed(speed);
            }
            string endpoint = hardwareEnabled ? CommUJointTransport.Endpoint(robotAddress) : null;
            Array.Copy(angles, targets, 14);
            Array.Copy(speeds, commandSpeeds, 14);
            for (int i = 0; i < 14; i++)
                velocities[i] = speed;
            Status =
                startup ? "Sending configured startup pose." : "Sending all-zero hardware pose.";
            return Submit(endpoint, CommUJointCommands.All(angles, speeds));
        }
        catch (Exception error)
        {
            return Fail(error.Message);
        }
    }

    public bool DisableIdle()
    {
        if (!hardwareEnabled || Busy)
            return Fail("Enable hardware and wait for the current movement first.");
        try
        {
            Status = "Requesting idle_off. Stop other command senders separately.";
            StartCoroutine(
                Deliver(CommUJointTransport.Endpoint(robotAddress), CommUJointCommands.IdleOff()));
            return true;
        }
        catch (Exception error)
        {
            return Fail(error.Message);
        }
    }

    private bool Submit(string endpoint, string json)
    {
        IsMoving = true;
        if (hardwareEnabled)
            StartCoroutine(Deliver(endpoint, json));
        else
        {
            Status = "PREVIEW ONLY. " + Status;
            LastResponse = "No hardware request sent for this preview command.";
        }
        return true;
    }

    private IEnumerator Deliver(string endpoint, string json)
    {
        sending = true;
        LastResponse = "Waiting for HTTP response. Physical position is unmeasured.";
        try
        {
            yield return transport.Send(
                endpoint, json,
                (ok, reply) =>
                {
                    LastResponse = reply;
                    if (!ok)
                    {
                        hardwareEnabled = false;
                        Array.Copy(current, targets, 14);
                        IsMoving = false;
                        Status = "Hardware request failed; robot position is unknown. " + reply;
                    }
                });
        }
        finally
        {
            sending = false;
        }
    }

    private bool Fail(string error)
    {
        Status = error;
        return false;
    }

    public bool SetSpeedScale(int id, float scale)
    {
        if (Busy)
            return Fail("Wait for the current request/preview movement to finish.");
        if (id < 0 || id >= joints.Length || !CommUJointProfile.Finite(scale) || scale <= 0)
            return Fail("Hardware speed scale must be finite and greater than zero.");
        joints[id].hardwareSpeedScale = scale;
        Status =
            $"Hardware {id}: speed scale set to {scale:F3}. Applies to future sends; no movement sent.";
        return true;
    }

    [Serializable]
    private sealed class Observation
    {
        public string utc;
        public int hardwareId;
        public string jointName;
        public int unityIndex;
        public float direction;
        public float offset;
        public float hardwareTarget;
        public float unityTarget;
        public float desiredSpeed;
        public float hardwareCommandSpeed;
        public float hardwareSpeedScale;
        public bool hardwareEnabled;
        public bool visuallyMatched;
        public string note;
        public string response;
    }

    public void RecordObservation(int id, bool matched, string note)
    {
        var joint = joints[id];
        var observation = new Observation { utc = DateTime.UtcNow.ToString("o"),
                                            hardwareId = id,
                                            jointName = joint.jointName,
                                            unityIndex = joint.unityIndex,
                                            direction = joint.direction,
                                            offset = joint.offset,
                                            hardwareTarget = targets[id],
                                            unityTarget = joint.ToUnity(targets[id]),
                                            desiredSpeed = velocities[id],
                                            hardwareCommandSpeed = commandSpeeds[id],
                                            hardwareSpeedScale = joint.hardwareSpeedScale,
                                            hardwareEnabled = hardwareEnabled,
                                            visuallyMatched = matched,
                                            note = note,
                                            response = LastResponse };
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(LogPath));
            File.AppendAllText(LogPath, JsonUtility.ToJson(observation) + "\n");
            Status = "Observation saved: " + LogPath;
        }
        catch (Exception error)
        {
            Fail("Could not save observation: " + error.Message);
        }
    }

    public void Tick(float seconds)
    {
        if (!initialized)
            return;
        IsMoving = false;
        for (int i = 0; i < current.Length; i++)
        {
            current[i] = Mathf.MoveTowards(current[i], targets[i], velocities[i] * seconds);
            if (!Mathf.Approximately(current[i], targets[i]))
                IsMoving = true;
        }
        ApplyPreview();
    }

    private void ApplyPreview()
    {
        var pose = new float[14];
        foreach (var joint in joints)
        {
            if (joint == null || !CS_JointLimitDefinition.IsValidIndex(joint.unityIndex))
                continue;
            pose[joint.unityIndex] = joint.ToUnity(current[joint.hardwareId]);
        }
        rig.controller.ApplyExternalPose(pose);
    }

    private void ConfigureViews()
    {
        viewWidth = Screen.width;
        viewHeight = Screen.height;
        float scale = CommUJointCheckPanel.Scale(viewWidth, viewHeight);
        float left =
            CommUJointCheckPanel.Width(viewWidth / scale) * scale / Mathf.Max(1, viewWidth);
        front.rect = new Rect(left, .5f, 1 - left, .5f);
        side.rect = new Rect(left, 0, 1 - left, .5f);
        float aspect = Mathf.Max(.1f, viewWidth * (1 - left) / (viewHeight * .5f));
        front.orthographicSize = side.orthographicSize = Mathf.Max(7.4f, 5 / aspect);
    }

    private void Start()
    {
        try
        {
            Initialize();
        }
        catch (Exception error)
        {
            Status = error.Message;
            Debug.LogException(error);
            enabled = false;
        }
    }

    private void Update()
    {
        if (!initialized)
            return;
        Tick(Time.unscaledDeltaTime);
        if (viewWidth != Screen.width || viewHeight != Screen.height)
            ConfigureViews();
    }

    private void OnGUI()
    {
        var previous = GUI.matrix;
        float scale = CommUJointCheckPanel.Scale(Screen.width, Screen.height);
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1));
        try
        {
            panel?.Draw(Screen.width / scale, Screen.height / scale);
        }
        finally
        {
            GUI.matrix = previous;
        }
    }

    private void OnDisable()
    {
        hardwareEnabled = false;
        (transport as IDisposable)?.Dispose();
        StopAllCoroutines();
        sending = false;
        Array.Copy(current, targets, 14);
        IsMoving = false;
    }

    private void OnDestroy()
    {
        if (rig)
            Destroy(rig.gameObject);
    }
}
}
