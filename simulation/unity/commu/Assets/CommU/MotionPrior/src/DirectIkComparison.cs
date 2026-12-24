using System;
using System.IO;
using UnityEngine;

[Serializable]
public class DirectIkFrame
{
    public float[] angles;
    public float[] human;
}
[Serializable]
public class DirectIkClip
{
    public string label;
    public bool armsOnly;
    public float hz;
    public float humanSpeed;
    public int[] parents;
    public DirectIkFrame[] frames;
}

[Serializable]
public class DirectIkChoice
{
    public string label, file, description, source;
    public int startSeconds, sourceSeconds;
}
[Serializable]
public class DirectIkCatalog
{
    public int version;
    public DirectIkChoice[] clips;
}

// Dedicated, offline, two-actor direct-IK preview. Does not connect to hardware.
public class DirectIkComparison : MonoBehaviour
{
    public GameObject robotPrefab;
    public string dataFolder = "outputs/ace_retargeting/direct_ik_20261207";
    public bool playing = true;
    public bool externalPlayback;
    public bool excludeHeadMotion;
    public bool armsOnly;
    public int clipIndex;
    DirectIkChoice[] clips = {
        new DirectIkChoice { label = "Quiet", file = "quiet.json",
                             description = "Original quiet comparison clip." },
        new DirectIkChoice { label = "Typical", file = "typical.json",
                             description = "Original typical comparison clip." },
        new DirectIkChoice { label = "Active", file = "active.json",
                             description = "Original active comparison clip." }
    };
    public MotionPriorRig RobotRig
    {
        get {
            return rig;
        }
    }
    public DirectIkClip Clip
    {
        get {
            return data;
        }
    }
    public float Duration
    {
        get {
            return data == null ? 0 : (data.frames.Length - 1) / data.hz;
        }
    }
    public int ClipCount
    {
        get {
            return clips.Length;
        }
    }
    public string CurrentLabel
    {
        get {
            return data == null ? "" : data.label;
        }
    }
    bool choosingMotion;
    Vector2 choiceScroll;
    readonly int[] shown = { 0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
    readonly int[] keypoints = { 0, 3, 12, 16, 17, 20, 21, 15 };
    MotionPriorRig rig;
    DirectIkClip data;
    Transform[] humanPoints = new Transform[22], robotPoints = new Transform[8];
    LineRenderer[] humanLines = new LineRenderer[22];
    Camera[] cameras = new Camera[4];
    Material material, pointMaterial;
    float clock;
    string error;
    readonly Vector3 humanOrigin = new Vector3(-8, 0, 0), robotOrigin = new Vector3(8, 0, 0);
    public void Initialize()
    {
        if (rig)
            return;
        if (!externalPlayback)
            LoadCatalog();
        material = new Material(Shader.Find("Sprites/Default"));
        pointMaterial = new Material(Shader.Find("CommU/Direct IK Point"));
        var robot = Instantiate(robotPrefab);
        robot.name = armsOnly ? "Arms-only IK CommU" : "Direct IK CommU";
        robot.transform.SetPositionAndRotation(robotOrigin, Quaternion.Euler(0, 180, 0));
        rig = robot.AddComponent<MotionPriorRig>();
        rig.Setup();
        rig.controller.BeginExternalControl();
        robot.transform.position += robotOrigin - rig.controller.Bone[0].position;
        Layer(robot, 30);
        var human = new GameObject("Calibrated BEAT2 human");
        foreach (int j in shown)
        {
            var p = Sphere("Human joint " + j, KeyColor(j), .13f);
            p.transform.SetParent(human.transform);
            humanPoints[j] = p.transform;
            Layer(p, 29);
            if (j != 0)
            {
                var l = new GameObject("Human bone " + j);
                l.transform.SetParent(human.transform);
                l.layer = 29;
                var line = l.AddComponent<LineRenderer>();
                line.sharedMaterial = material;
                line.startWidth = line.endWidth = .075f;
                line.startColor = line.endColor = new Color(.22f, .32f, .45f);
                line.positionCount = 2;
                humanLines[j] = line;
            }
        }
        Transform[] anchors = { rig.controller.Bone[0], rig.controller.Bone[1],
                                rig.controller.Bone[2], rig.controller.Bone[3],
                                rig.controller.Bone[4], rig.leftHandPoint,
                                rig.rightHandPoint,     rig.headPoint };
        for (int k = 0; k < anchors.Length; k++)
        {
            var p = Sphere("Mapped robot point " + k, KeyColor(keypoints[k]), .19f);
            p.transform.SetParent(anchors[k], false);
            robotPoints[k] = p.transform;
            Layer(p, 30);
            if (armsOnly && (k == 2 || k == 7))
                p.SetActive(false);
        }
        var light = new GameObject("Preview light").AddComponent<Light>();
        light.type = LightType.Directional;
        light.intensity = 1.2f;
        light.transform.rotation = Quaternion.Euler(45, 35, 0);
        RenderSettings.ambientLight = new Color(.65f, .65f, .65f);
        for (int i = 0; i < 4; i++)
        {
            var cam =
                new GameObject((i < 2 ? "Front" : "Side") + (i % 2 == 0 ? " human" : " robot"))
                    .AddComponent<Camera>();
            cameras[i] = cam;
            Vector3 center = (i % 2 == 0 ? humanOrigin : robotOrigin) + Vector3.up * 6.1f;
            cam.transform.position =
                center + (i < 2 ? new Vector3(0, 0, -40) : new Vector3(40, 0, 0));
            cam.transform.LookAt(center);
            cam.orthographic = true;
            cam.orthographicSize = 7.4f;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(.95f, .96f, .98f);
            cam.cullingMask = 1 << (i % 2 == 0 ? 29 : 30);
            cam.rect = new Rect(i % 2 * .5f, i < 2 ? .5f : 0, .5f, .5f);
        }
        if (!externalPlayback)
            LoadClip(clipIndex);
    }
    GameObject Sphere(string title, Color color, float radius)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        go.name = title;
        go.transform.localScale = Vector3.one * radius * 2;
        go.GetComponent<Renderer>().material = pointMaterial;
        go.GetComponent<Renderer>().material.color = color;
        DestroyImmediate(go.GetComponent<Collider>());
        return go;
    }
    static Color KeyColor(int j)
    {
        if (j == 20)
            return Color.cyan;
        if (j == 21)
            return new Color(.6f, .2f, .9f);
        if (j == 15)
            return Color.black;
        if (j == 0)
            return Color.red;
        if (j == 3)
            return new Color(1, .7f, 0);
        if (j == 12)
            return new Color(.1f, .7f, .25f);
        return new Color(.2f, .35f, .6f);
    }
    static void Layer(GameObject go, int layer)
    {
        foreach (var t in go.GetComponentsInChildren<Transform>(true))
            t.gameObject.layer = layer;
    }
    void Start()
    {
        try
        {
            Initialize();
        }
        catch (Exception e)
        {
            error = e.Message;
            Debug.LogException(e);
        }
    }
    string DataPath(string file)
    {
        string root = Path.GetFullPath(Path.Combine(Application.dataPath, "../../../.."));
        return Path.Combine(root, dataFolder, file);
    }
    void LoadCatalog()
    {
        string path = DataPath("catalog.json");
        if (!File.Exists(path))
            return; // Existing three-clip and arms-only versions.
        var catalog = JsonUtility.FromJson<DirectIkCatalog>(File.ReadAllText(path));
        if (catalog == null || catalog.clips == null || catalog.clips.Length == 0)
            throw new InvalidDataException("Empty direct IK motion catalog");
        foreach (var choice in catalog.clips)
            if (string.IsNullOrEmpty(choice.file) || !File.Exists(DataPath(choice.file)))
                throw new FileNotFoundException("Missing direct IK motion", choice.file);
        clips = catalog.clips;
    }
    public void LoadClip(int index)
    {
        clipIndex = Mathf.Clamp(index, 0, clips.Length - 1);
        data =
            JsonUtility.FromJson<DirectIkClip>(File.ReadAllText(DataPath(clips[clipIndex].file)));
        if (data.armsOnly != armsOnly)
            throw new InvalidDataException(
                "Comparison mode and clip data disagree; use the matching Direct IK menu entry");
        if (data.frames == null || data.frames.Length < 2)
            throw new InvalidDataException("Missing direct IK frames");
        clock = 0;
        SetFrame(0);
    }
    public void LoadExternalClip(string path)
    {
        if (!externalPlayback)
            throw new InvalidOperationException("External clip requires external playback mode");
        var loaded = JsonUtility.FromJson<DirectIkClip>(File.ReadAllText(path));
        if (loaded == null || loaded.frames == null || loaded.frames.Length < 2 || loaded.hz <= 0)
            throw new InvalidDataException("Invalid generated motion clip");
        foreach (var frame in loaded.frames)
            if (frame.angles == null || frame.angles.Length != 14 || frame.human == null ||
                frame.human.Length != 66)
                throw new InvalidDataException("Invalid generated frame dimensions");
        data = loaded;
        armsOnly = data.armsOnly;
        clock = 0;
        if (robotPoints[2])
            robotPoints[2].gameObject.SetActive(!armsOnly);
        if (robotPoints[7])
            robotPoints[7].gameObject.SetActive(!armsOnly);
        SetFrame(0);
    }
    public void SetViewport(Rect area)
    {
        float aspect = Mathf.Max(.1f, Screen.width * area.width / (Screen.height * area.height));
        for (int i = 0; i < 4; i++)
        {
            cameras[i].rect =
                new Rect(area.x + (i % 2) * area.width / 2, area.y + (i < 2 ? area.height / 2 : 0),
                         area.width / 2, area.height / 2);
            cameras[i].orthographicSize = Mathf.Max(7.4f, 7.5f / aspect);
        }
    }
    public void SetFrame(int frame)
    {
        frame = Mathf.Clamp(frame, 0, data.frames.Length - 1);
        var f = data.frames[frame];
        var angles = new float[14];
        Array.Copy(f.angles, angles, Math.Min(f.angles.Length, 14));
        if (armsOnly)
        {
            angles[0] = angles[1] = angles[6] = angles[7] = angles[8] = 0;
        }
        if (excludeHeadMotion)
        {
            angles[6] = angles[7] = angles[8] = 0;
        }
        rig.controller.ApplyExternalPose(angles);
        foreach (int j in shown)
        {
            int k = j * 3;
            humanPoints[j].position =
                humanOrigin + new Vector3(f.human[k + 1], f.human[k + 2], -f.human[k]);
        }
        foreach (int j in shown)
            if (j != 0 && humanPoints[data.parents[j]])
            {
                humanLines[j].SetPosition(0, humanPoints[data.parents[j]].position);
                humanLines[j].SetPosition(1, humanPoints[j].position);
            }
    }
    void Update()
    {
        if (externalPlayback || data == null)
            return;
        if (playing)
            clock = Mathf.Min(clock + Time.deltaTime, (data.frames.Length - 1) / data.hz);
        SetFrame(Mathf.FloorToInt(clock * data.hz));
    }
    void OnGUI()
    {
        if (externalPlayback)
            return;
        GUI.color = Color.black;
        GUI.Label(new Rect(12, 4, Screen.width - 24, 25),
                  armsOnly
                      ? "ARMS ONLY · front above, side below | cyan: left wrist/tip · purple: " +
                            "right wrist/tip | CommU torso and head held neutral"
                      : "Calibrated human → direct grid IK | front above, side below | cyan: " +
                            "left wrist/tip · purple: right wrist/tip · green: neck · black: head");
        GUI.Label(new Rect(12, 30, 300, 25), "HUMAN · fitted arms-down reference");
        GUI.Label(new Rect(Screen.width / 2 + 12, 30, 350, 25),
                  armsOnly ? "COMMU · arms only; torso/head neutral"
                           : "COMMU · joint and speed limits enforced");
        GUI.color = Color.white;
        if (error != null)
        {
            GUI.Label(new Rect(20, 65, 1000, 80), error);
            return;
        }
        if (data == null)
            return;
        float y = Screen.height - 68;
        if (GUI.Button(new Rect(12, y, 175, 28), "Choose motion (" + clips.Length + ")"))
            choosingMotion = !choosingMotion;
        if (GUI.Button(new Rect(195, y, 65, 28), "Previous"))
            LoadClip((clipIndex + clips.Length - 1) % clips.Length);
        if (GUI.Button(new Rect(268, y, 65, 28), "Next"))
            LoadClip((clipIndex + 1) % clips.Length);
        if (GUI.Button(new Rect(341, y, 75, 28), playing ? "Pause" : "Play"))
            playing = !playing;
        if (GUI.Button(new Rect(424, y, 75, 28), "Restart"))
        {
            clock = 0;
            SetFrame(0);
        }
        GUI.color = Color.black;
        GUI.Label(new Rect(510, y, Screen.width - 520, 28),
                  (clipIndex + 1) + "/" + clips.Length + " · " + data.label + " · source " +
                      data.humanSpeed.ToString("0.##") + "×");
        float duration = (data.frames.Length - 1) / data.hz;
        GUI.Label(new Rect(12, Screen.height - 32, 70, 25), clock.ToString("F1") + " s");
        GUI.color = Color.white;
        float seek = GUI.HorizontalSlider(
            new Rect(80, Screen.height - 23, Mathf.Max(50, Screen.width - 170), 20), clock, 0,
            duration);
        if (Mathf.Abs(seek - clock) > .001f)
        {
            clock = seek;
            SetFrame(Mathf.FloorToInt(clock * data.hz));
        }
        GUI.color = Color.black;
        GUI.Label(new Rect(Screen.width - 80, Screen.height - 32, 75, 25),
                  duration.ToString("F1") + " s");
        if (choosingMotion)
            DrawMotionChoices();
    }
    void DrawMotionChoices()
    {
        float width = Mathf.Min(850, Screen.width - 24),
              height = Mathf.Max(100, Mathf.Min(480, Screen.height - 150));
        var area = new Rect(12, 65, width, height);
        GUI.color = new Color(.97f, .98f, .99f, .98f);
        GUI.DrawTexture(area, Texture2D.whiteTexture);
        GUI.color = Color.black;
        GUI.Label(new Rect(24, 72, width - 75, 24),
                  "Choose a human motion — all clips use the same IK settings");
        GUI.color = Color.white;
        if (GUI.Button(new Rect(12 + width - 40, 69, 30, 23), "×"))
        {
            choosingMotion = false;
            return;
        }
        var style = new GUIStyle(GUI.skin.button) { alignment = TextAnchor.MiddleLeft,
                                                    wordWrap = true, fontSize = 13 };
        style.normal.textColor = style.hover.textColor = style.active.textColor = Color.black;
        choiceScroll = GUI.BeginScrollView(new Rect(20, 100, width - 16, height - 43), choiceScroll,
                                           new Rect(0, 0, width - 40, clips.Length * 62));
        for (int i = 0; i < clips.Length; i++)
        {
            var choice = clips[i];
            string source = string.IsNullOrEmpty(choice.source)
                                ? ""
                                : choice.source + " · " + choice.startSeconds + "–" +
                                      (choice.startSeconds + choice.sourceSeconds) + " s";
            string label = (i == clipIndex ? "▶ " : "") + (i + 1) + ". " + choice.label + "\n" +
                           choice.description + "  " + source;
            GUI.backgroundColor = i == clipIndex ? new Color(.7f, .87f, 1) : Color.white;
            if (GUI.Button(new Rect(0, i * 62, width - 58, 57), label, style))
            {
                LoadClip(i);
                choosingMotion = false;
            }
        }
        GUI.EndScrollView();
        GUI.backgroundColor = Color.white;
    }
}
