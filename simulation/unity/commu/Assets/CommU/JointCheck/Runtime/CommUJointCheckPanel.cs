using System.Globalization;
using UnityEngine;

namespace CommU.JointCheck
{
/// <summary>Explicit joint selection, target entry and live preview calibration.</summary>
public sealed class CommUJointCheckPanel
{
    private readonly CommUJointCheck scene;
    private int selected;
    private float target;
    private string angleText;
    private string speedText = "5";
    private string stepText = "2";
    private string offsetText;
    private string speedScaleText;
    private int signChoice;
    private string note = "";
    private Vector2 scroll;
    private GUIStyle heading;
    private GUIStyle wrapped;
    private GUIStyle muted;

    public static float Scale(int screenWidth,
                              int screenHeight) => Mathf.Max(1, Mathf.Min(screenWidth / 1440f,
                                                                          screenHeight / 1000f));

    public static float Width(float screenWidth) => Mathf.Min(440,
                                                              Mathf.Max(300, screenWidth * .36f));

    public CommUJointCheckPanel(CommUJointCheck scene)
    {
        this.scene = scene;
        Select(0);
    }

    private void Select(int id)
    {
        selected = id;
        target = scene.Target(id);
        angleText = Number(target);
        offsetText = Number(scene.joints[id].offset);
        speedScaleText = Number(scene.joints[id].hardwareSpeedScale);
        signChoice = scene.joints[id].direction > 0 ? 0 : 1;
    }

    private static string Number(float value) => value.ToString("0.###",
                                                                CultureInfo.InvariantCulture);
    private static bool Parse(string text, out float value) =>
        float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value) &&
        CommUJointProfile.Finite(value);

    public void Draw(float screenWidth, float screenHeight)
    {
        if (heading == null)
        {
            heading = new GUIStyle(GUI.skin.label) { fontSize = 19, fontStyle = FontStyle.Bold,
                                                     wordWrap = true };
            wrapped = new GUIStyle(GUI.skin.label) { wordWrap = true, fontSize = 13 };
            muted = new GUIStyle(wrapped);
            muted.normal.textColor = new Color(.7f, .76f, .8f);
        }
        float width = Width(screenWidth);
        var oldColor = GUI.color;
        GUI.color = new Color(.09f, .11f, .14f, 1);
        GUI.DrawTexture(new Rect(0, 0, width, screenHeight), Texture2D.whiteTexture);
        GUI.color = oldColor;
        GUILayout.BeginArea(new Rect(12, 10, width - 24, screenHeight - 20));
        scroll = GUILayout.BeginScrollView(scroll);
        GUILayout.Label("CommU joint check", heading);
        GUILayout.Label("Compare a commanded Unity pose with the real robot.", wrapped);
        GUILayout.Space(8);
        GUILayout.Label(scene.HardwareEnabled ? "HARDWARE ENABLED" : "PREVIEW ONLY", heading);
        GUILayout.Label("Robot URL", muted);
        bool oldEnabled = GUI.enabled;
        GUI.enabled = !scene.Busy && !scene.HardwareEnabled;
        scene.robotAddress = GUILayout.TextField(scene.robotAddress);
        GUI.enabled = oldEnabled;
        bool enabled = GUILayout.Toggle(scene.HardwareEnabled, " Enable real robot commands");
        if (enabled != scene.HardwareEnabled)
            scene.SetHardwareEnabled(enabled);
        GUI.enabled = !scene.Busy && scene.HardwareEnabled;
        if (GUILayout.Button("Disable robot idle motion", GUILayout.Height(27)))
            scene.DisableIdle();
        GUI.enabled = oldEnabled;
        GUILayout.Label("Stop other command senders separately. Enabling hardware sends nothing.",
                        muted);
        GUILayout.Space(8);

        var labels = new string[14];
        for (int i = 0; i < labels.Length; i++)
            labels[i] = $"{i:00}  {scene.joints[i].jointName}";
        int choice = GUILayout.SelectionGrid(selected, labels, 2, GUILayout.Height(180));
        if (choice != selected)
            Select(choice);
        var joint = scene.joints[selected];
        GUILayout.Space(6);
        GUILayout.Label($"Hardware {selected}: {joint.jointName}", heading);
        GUILayout.Label(
            $"Unity [{joint.unityIndex}] {(CommUJoint)joint.unityIndex} / {joint.boneAxis}",
            wrapped);
        GUILayout.Label(
            $"Hardware: {joint.minimum} to {joint.maximum} deg; command speed cap {joint.maximumSpeed}",
            muted);

        Vector2 range;
        try
        {
            range = joint.TestRange;
        }
        catch (System.Exception error)
        {
            GUILayout.Label(error.Message, wrapped);
            GUILayout.EndScrollView();
            GUILayout.EndArea();
            return;
        }
        GUILayout.Label($"Shared test range: {range.x:F1} to {range.y:F1} deg", wrapped);
        float mapped = joint.ToUnity(scene.Current(selected));
        float applied = scene.Rig.controller.JointAngles[joint.unityIndex];
        GUILayout.Label($"Preview: HW {scene.Current(selected):F1} -> Unity {applied:F1} deg",
                        muted);
        if (Mathf.Abs(mapped - applied) > .001f)
            GUILayout.Label(
                $"PREVIEW CLAMPED: mapping requested {mapped:F1} degrees. Choose a target inside the shared range.",
                wrapped);
        GUILayout.Label("Absolute hardware target (degrees)", wrapped);
        angleText = GUILayout.TextField(angleText);
        bool validAngle = Parse(angleText, out var parsedAngle);
        if (validAngle)
            target = parsedAngle;
        if (range.x <= range.y)
        {
            float slider =
                GUILayout.HorizontalSlider(Mathf.Clamp(target, range.x, range.y), range.x, range.y);
            if (Mathf.Abs(slider - Mathf.Clamp(target, range.x, range.y)) > .001f)
                angleText = Number(target = Mathf.Round(slider * 10) / 10);
        }
        GUILayout.BeginHorizontal();
        GUILayout.Label("Step", GUILayout.Width(35));
        stepText = GUILayout.TextField(stepText, GUILayout.Width(50));
        bool validStep = Parse(stepText, out var step) && step > 0;
        GUI.enabled = validStep && range.x <= range.y;
        if (GUILayout.Button("- step"))
            angleText = Number(target = Mathf.Clamp(target - step, range.x, range.y));
        if (GUILayout.Button("+ step"))
            angleText = Number(target = Mathf.Clamp(target + step, range.x, range.y));
        GUI.enabled = oldEnabled;
        GUILayout.EndHorizontal();
        GUILayout.BeginHorizontal();
        GUILayout.Label("Desired deg/s", GUILayout.Width(110));
        speedText = GUILayout.TextField(speedText);
        GUILayout.EndHorizontal();
        bool validSpeed = Parse(speedText, out var speed) && speed > 0;
        GUILayout.BeginHorizontal();
        GUILayout.Label("Robot speed scale", GUILayout.Width(125));
        GUI.enabled = !scene.Busy;
        speedScaleText = GUILayout.TextField(speedScaleText, GUILayout.Width(65));
        if (GUILayout.Button("Apply scale") && Parse(speedScaleText, out var scale))
            scene.SetSpeedScale(selected, scale);
        GUI.enabled = oldEnabled;
        GUILayout.EndHorizontal();
        GUILayout.Label(
            $"Robot command = desired x {joint.hardwareSpeedScale:0.###}. Below 1 slows the real robot; Unity timing stays fixed.",
            muted);
        if (validSpeed)
            GUILayout.Label(
                $"Desired: {speed:F2} deg/s | robot parameter: {speed * joint.hardwareSpeedScale:F2}",
                muted);
        GUI.enabled = !scene.Busy && validAngle && validSpeed;
        if (GUILayout.Button(scene.HardwareEnabled ? "SEND SELECTED TO BOTH"
                                                   : "Apply selected to preview",
                             GUILayout.Height(34)))
            scene.SendJoint(selected, target, speed);
        GUI.enabled = !scene.Busy && validSpeed;
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("All-zero pose", GUILayout.Height(29)))
            scene.SendPose(false, speed);
        if (GUILayout.Button("Startup pose", GUILayout.Height(29)))
            scene.SendPose(true, speed);
        GUILayout.EndHorizontal();
        GUI.enabled = oldEnabled;
        GUILayout.Label("Pose buttons affect all 14 joints when hardware is enabled.", muted);
        GUILayout.Label(scene.Status, wrapped);
        GUILayout.Label(scene.LastResponse, muted);
        GUILayout.Space(9);

        GUILayout.Label("Preview calibration", heading);
        GUILayout.Label("Unity angle = (hardware angle + offset) x direction", muted);
        GUI.enabled = !scene.Busy;
        signChoice = GUILayout.Toolbar(signChoice, new[] { "Direction +1", "Direction -1" });
        GUILayout.BeginHorizontal();
        GUILayout.Label("Offset (deg)", GUILayout.Width(110));
        offsetText = GUILayout.TextField(offsetText);
        GUILayout.EndHorizontal();
        if (GUILayout.Button("Apply preview mapping") && Parse(offsetText, out var offset))
        {
            joint.direction = signChoice == 0 ? 1 : -1;
            joint.offset = offset;
        }
        GUI.enabled = oldEnabled;
        GUILayout.Label(
            "Defaults use prefab direction/offset values, which still need physical verification. Live edits are session-only; edit the scene Inspector before Play to keep them.",
            muted);
        GUILayout.Space(8);
        GUILayout.Label("Record your observation", heading);
        note = GUILayout.TextField(note);
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Looks matched"))
            scene.RecordObservation(selected, true, note);
        if (GUILayout.Button("Mismatch"))
            scene.RecordObservation(selected, false, note);
        GUILayout.EndHorizontal();
        GUILayout.Label("Logs: " + scene.LogPath, muted);
        GUILayout.Space(8);
        GUILayout.Label(
            "No servo position feedback. Preview timing is estimated. Disabling hardware does not stop an issued movement; keep physical power control reachable.",
            wrapped);
        GUILayout.EndScrollView();
        GUILayout.EndArea();

        GUI.Box(new Rect(width + 8, 8, 200, 25), "FRONT / commanded pose");
        GUI.Box(new Rect(width + 8, screenHeight / 2f + 8, 200, 25), "SIDE / commanded pose");
    }
}
}
