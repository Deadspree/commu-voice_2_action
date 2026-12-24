using System;
using UnityEngine;

// Shared CommU controller and calibrated markers for the speech-motion preview.
public class MotionPriorRig : MonoBehaviour
{
    public CS_TestRotateBones controller;
    public Transform basePoint, torsoPoint, headPoint, leftHandPoint, rightHandPoint;
    public static readonly string[] JointNames = {
        "body_yaw",      "body_pitch", "right_arm_pitch", "right_arm_roll", "left_arm_pitch",
        "left_arm_roll", "head_pitch", "head_yaw",        "head_roll"
    };
    public static readonly string[] Mapping = { "Body_C.euler.x",  "Body_C.euler.y",
                                                "Arm_R_C.euler.x", "Arm_R_C.euler.z",
                                                "Arm_L_C.euler.x", "Arm_L_C.euler.z",
                                                "Face_C.euler.x",  "Face_C.euler.y",
                                                "Face_C.euler.z" };
    public Transform[] Endpoints
    {
        get {
            return new[] { leftHandPoint, rightHandPoint, headPoint };
        }
    }
    public Transform[] Markers
    {
        get {
            return new[] { basePoint, torsoPoint, headPoint, leftHandPoint, rightHandPoint };
        }
    }
    public static readonly string[] MarkerNames = { "base", "torso", "head", "left_hand",
                                                    "right_hand" };
    public static readonly Vector3[] Offsets = {
        new Vector3(0, 1.08004f, 0), new Vector3(0, 2.55f, 0), new Vector3(0, 2.15f, -.14f),
        new Vector3(1.53253f, -4.38327f, .04293f), new Vector3(-1.53253f, -4.38327f, .04293f)
    };
    public static float[] Array(Vector3 p)
    {
        return new[] { p.x, p.y, p.z };
    }
    public static float[] Array(Quaternion q)
    {
        return new[] { q.x, q.y, q.z, q.w };
    }
    public Vector3 TorsoPosition
    {
        get {
            return Quaternion.Inverse(basePoint.rotation) *
                   (torsoPoint.position - basePoint.position);
        }
    }
    public Quaternion TorsoRotation
    {
        get {
            return Quaternion.Inverse(basePoint.rotation) * torsoPoint.rotation;
        }
    }
    public Vector3 LocalEndpoint(int i)
    {
        return Quaternion.Inverse(torsoPoint.rotation) *
               (Endpoints[i].position - torsoPoint.position);
    }
    public static Vector3 Canonical(Vector3 p)
    {
        return new Vector3(p.z, -p.x, p.y);
    }
    public static Vector3 FromCanonical(Vector3 p)
    {
        return new Vector3(-p.y, p.z, p.x);
    }

    public void Setup()
    {
        if (!controller)
            controller = GetComponentInChildren<CS_TestRotateBones>();
        if (!controller || controller.Bone.Length < 10)
            throw new InvalidOperationException("Missing CommU controller/bones");
        // Explicit allow-list prevents receivers, gaze, gamepad and collectors competing.
        foreach (var script in GetComponentsInChildren<MonoBehaviour>(true))
            if (script != controller && script != this)
                script.enabled = false;
        var parents = new[] { controller.Bone[0], controller.Bone[1], controller.Bone[2],
                              controller.Bone[3], controller.Bone[4] };
        var points = new Transform[5];
        for (int i = 0; i < 5; i++)
        {
            if (!parents[i])
                throw new InvalidOperationException("Missing marker parent");
            string n = "MotionPrior_" + MarkerNames[i];
            points[i] = parents[i].Find(n);
            if (!points[i])
            {
                points[i] = new GameObject(n).transform;
                points[i].SetParent(parents[i], false);
            }
            points[i].localPosition = Offsets[i];
            points[i].localRotation = Quaternion.identity;
        }
        basePoint = points[0];
        torsoPoint = points[1];
        headPoint = points[2];
        leftHandPoint = points[3];
        rightHandPoint = points[4];
    }
    void OnDrawGizmos()
    {
        var colors =
            new[] { Color.red, Color.yellow, Color.black, Color.cyan, new Color(.65f, .2f, 1) };
        var points = Markers;
        for (int i = 0; i < points.Length; i++)
            if (points[i])
            {
                Gizmos.color = colors[i];
                Gizmos.DrawSphere(points[i].position, .09f);
#if UNITY_EDITOR
                var previousDepth = UnityEditor.Handles.zTest;
                var previousColor = UnityEditor.Handles.color;
                UnityEditor.Handles.zTest = UnityEngine.Rendering.CompareFunction.Always;
                UnityEditor.Handles.color = colors[i];
                UnityEditor.Handles.SphereHandleCap(0, points[i].position, Quaternion.identity,
                                                    .18f, EventType.Repaint);
                UnityEditor.Handles.Label(points[i].position + Vector3.up * .2f, MarkerNames[i]);
                UnityEditor.Handles.zTest = previousDepth;
                UnityEditor.Handles.color = previousColor;
#endif
                if (i < 2)
                {
                    Gizmos.color = Color.red;
                    Gizmos.DrawRay(points[i].position, points[i].right * .7f);
                    Gizmos.color = Color.green;
                    Gizmos.DrawRay(points[i].position, points[i].up * .7f);
                    Gizmos.color = Color.blue;
                    Gizmos.DrawRay(points[i].position, points[i].forward * .7f);
                }
            }
    }
}
