using System;
using UnityEngine;

namespace CommU.JointCheck
{
public static class CommUJointCommands
{
    [Serializable]
    private class Envelope
    {
        public string id = Guid.NewGuid().ToString();
        public string topic = "command";
        public int client = 0;
        public string room = "unity_joint_check";
        public int commu = 0;
        public string messageClass;
        public string label;
    }

    [Serializable]
    private sealed class Move : Envelope
    {
        public int joint;
        public float angle;
        public float speed;
    }

    [Serializable]
    private sealed class Pose : Envelope
    {
        public int[] joints;
        public float[] angles;
        public float[] speeds;
    }

    private static string Json(object value) =>
        JsonUtility.ToJson(value).Replace("\"messageClass\":", "\"@class\":");

    public static string Single(int joint, float angle, float speed) =>
        Json(new Move { messageClass = "commu.message.MoveInfo", label = "move", joint = joint,
                        angle = angle, speed = speed });

    public static string All(float[] angles, float[] speeds)
    {
        if (angles == null || speeds == null || angles.Length != 14 || speeds.Length != 14)
            throw new ArgumentException("Pose commands require 14 angles and 14 speeds.");
        var ids = new int[angles.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = i;
        }
        return Selected(ids, angles, speeds);
    }

    public static string Selected(int[] ids, float[] angles, float[] speeds)
    {
        if (ids == null || angles == null || speeds == null || ids.Length == 0 ||
            ids.Length != angles.Length || ids.Length != speeds.Length)
            throw new ArgumentException("Pose command dimensions disagree.");
        var seen = new bool[14];
        for (int i = 0; i < ids.Length; i++)
        {
            if (ids[i] < 0 || ids[i] >= 14 || seen[ids[i]] ||
                !CommUJointProfile.Finite(angles[i]) || !CommUJointProfile.Finite(speeds[i]) ||
                speeds[i] <= 0)
                throw new ArgumentException("Invalid pose command.");
            seen[ids[i]] = true;
        }
        return Json(new Pose { messageClass = "commu.message.MoveMultiInfo", label = "move_multi",
                               joints = ids, angles = angles, speeds = speeds });
    }

    public static string IdleOff() =>
        Json(new Envelope { messageClass = "commu.message.CommandInfo", label = "idle_off" });
}
}
