using System;
using System.Collections.Generic;
using CommU.JointCheck;
using UnityEngine;

namespace CommU.Hardware
{
public sealed class BodyPoseCommand
{
    public readonly int[] Joints;
    public readonly float[] Angles;
    public readonly float[] Speeds;
    public string Json => CommUJointCommands.Selected(Joints, Angles, Speeds);

    public BodyPoseCommand(int[] joints, float[] angles, float[] speeds)
    {
        Joints = joints;
        Angles = angles;
        Speeds = speeds;
    }
}

/// <summary>A validated, immutable snapshot of the nine body channels in hardware space.</summary>
public sealed class BodyMotionPlan
{
    public const float CommandInterval = .1f;
    // Same desired Unity-channel speeds used by the sentence player's pose transition.
    private static readonly float[] PreparationSpeeds = { 45, 45, 90, 90, 90, 90, 30, 30, 30 };
    private readonly CommUJointProfile[] joints;
    private readonly float[,] angles;
    private readonly float hz;
    public float Duration { get; }

    public BodyMotionPlan(DirectIkClip clip, CommUJointProfile[] calibration, bool excludeHead)
    {
        CommUHardwareProfile.Validate(calibration);
        if (clip == null || clip.frames == null || clip.frames.Length < 2 ||
            !CommUJointProfile.Finite(clip.hz) || clip.hz <= 0)
            throw new ArgumentException("Invalid body clip timeline.");
        hz = clip.hz;
        Duration = (clip.frames.Length - 1) / hz;
        if (!CommUJointProfile.Finite(Duration) || Duration > 120)
            throw new ArgumentException("Hardware clip duration must be at most 120 seconds.");
        joints = new CommUJointProfile[9];
        angles = new float[clip.frames.Length, 9];
        for (int id = 0; id < 9; id++)
            joints[id] =
                JsonUtility.FromJson<CommUJointProfile>(JsonUtility.ToJson(calibration[id]));
        for (int f = 0; f < clip.frames.Length; f++)
        {
            var source = clip.frames[f]?.angles;
            if (source == null || source.Length != 14)
                throw new ArgumentException($"Invalid body frame {f}.");
            for (int id = 0; id < 9; id++)
            {
                var joint = joints[id];
                int u = joint.unityIndex;
                float unity = source[u];
                if (!CommUJointProfile.Finite(unity))
                    throw new ArgumentException($"Nonfinite body channel {u} at frame {f}.");
                if ((clip.armsOnly && (u < 2 || u >= 6)) || (excludeHead && u >= 6))
                    unity = 0;
                float hardware = joint.ToHardware(unity);
                float speed = f == 0 ? 1 : Mathf.Abs(hardware - angles[f - 1, id]) * hz;
                try
                {
                    joint.Validate(hardware, Mathf.Max(.001f, speed));
                }
                catch (ArgumentException error)
                {
                    throw new ArgumentException(
                        $"Hardware joint {id} ({joint.jointName}) at {f / hz:F3}s: {error.Message}",
                        error);
                }
                angles[f, id] = hardware;
            }
        }
    }

    public float HardwareAngle(float time, int id)
    {
        float index = Mathf.Clamp(time * hz, 0, angles.GetLength(0) - 1);
        int first = Mathf.FloorToInt(index), last = Mathf.Min(first + 1, angles.GetLength(0) - 1);
        return Mathf.Lerp(angles[first, id], angles[last, id], index - first);
    }

    public float[] UnityPose(float time)
    {
        var result = new float[14];
        for (int id = 0; id < 9; id++)
            result[joints[id].unityIndex] = joints[id].ToUnity(HardwareAngle(time, id));
        return result;
    }

    public BodyPoseCommand Segment(float from, float to)
    {
        if (!CommUJointProfile.Finite(from) || !CommUJointProfile.Finite(to) || from < 0 ||
            to > Duration + .0001f || to <= from)
            throw new ArgumentException("Invalid hardware segment timeline.");
        var ids = new List<int>();
        var targets = new List<float>();
        var speeds = new List<float>();
        for (int id = 0; id < 9; id++)
        {
            float target = HardwareAngle(to, id);
            float difference = Mathf.Abs(target - HardwareAngle(from, id));
            if (difference < .00001f)
                continue;
            float desired = difference / (to - from);
            // The validated linear source cannot exceed this cap; absorb interpolation roundoff.
            desired = Mathf.Min(desired, joints[id].maximumSpeed / joints[id].hardwareSpeedScale);
            joints[id].Validate(target, desired);
            ids.Add(id);
            targets.Add(target);
            speeds.Add(joints[id].CommandSpeed(desired));
        }
        return ids.Count == 0
                   ? null
                   : new BodyPoseCommand(ids.ToArray(), targets.ToArray(), speeds.ToArray());
    }

    public BodyPoseCommand Preparation(float time, out float duration)
    {
        var ids = new int[9];
        var targets = new float[9];
        var speeds = new float[9];
        duration = .35f;
        for (int id = 0; id < 9; id++)
        {
            var joint = joints[id];
            ids[id] = id;
            targets[id] = HardwareAngle(time, id);
            float desired = Mathf.Min(PreparationSpeeds[joint.unityIndex],
                                      joint.maximumSpeed / joint.hardwareSpeedScale);
            joint.Validate(targets[id], desired);
            speeds[id] = joint.CommandSpeed(desired);
            // Physical position is unknown: allow travel from either hardware endpoint.
            float distance = Mathf.Max(Mathf.Abs(targets[id] - joint.minimum),
                                       Mathf.Abs(targets[id] - joint.maximum));
            duration = Mathf.Max(duration, distance / desired + .2f);
        }
        return new BodyPoseCommand(ids, targets, speeds);
    }
}
}
