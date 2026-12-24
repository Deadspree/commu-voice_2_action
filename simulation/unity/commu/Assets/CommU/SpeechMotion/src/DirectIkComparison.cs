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

// Shared generated-motion preview. The sentence player owns loading and playback.
public class DirectIkComparison : MonoBehaviour
{
    public GameObject robotPrefab;
    public bool playing = true;
    public bool externalPlayback;
    public bool excludeHeadMotion;
    public bool armsOnly;
    public bool bodyOnly;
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
    public string CurrentLabel
    {
        get {
            return data == null ? "" : data.label;
        }
    }
    readonly int[] shown = { 0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
    readonly int[] keypoints = { 0, 3, 12, 16, 17, 20, 21, 15 };
    MotionPriorRig rig;
    DirectIkClip data;
    Transform[] humanPoints = new Transform[22], robotPoints = new Transform[8];
    LineRenderer[] humanLines = new LineRenderer[22];
    Camera[] cameras = new Camera[4];
    Material material, pointMaterial;
    readonly Vector3 humanOrigin = new Vector3(-8, 0, 0), robotOrigin = new Vector3(8, 0, 0);
    public void Initialize()
    {
        if (rig)
            return;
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
        var human = new GameObject("EMAGE human skeleton");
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
            Debug.LogException(e);
        }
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
        if (bodyOnly)
            Array.Clear(angles, 9, 5);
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
}
