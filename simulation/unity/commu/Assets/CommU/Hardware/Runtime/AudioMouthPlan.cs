using System;
using System.Collections.Generic;
using CommU.JointCheck;
using UnityEngine;

namespace CommU.Hardware
{
/// <summary>Audio envelope drives only the calibrated mouth, independently of facial
/// remapping.</summary>
public sealed class AudioMouthPlan
{
    private const float Step = .1f;
    private readonly CommUJointProfile joint;
    private readonly float[] angles;
    private readonly float degreesPerSecond;
    public float Duration { get; }
    public float Closed => joint.startupAngle;
    public float CommandSpeed => joint.CommandSpeed(degreesPerSecond);

    public AudioMouthPlan(float[] samples, int rate, CommUJointProfile calibration)
    {
        if (samples == null || samples.Length < 2 || rate <= 0 || calibration == null ||
            calibration.hardwareId != 13)
            throw new ArgumentException("Invalid mouth audio or calibration.");
        joint = JsonUtility.FromJson<CommUJointProfile>(JsonUtility.ToJson(calibration));
        joint.ValidateMapping();
        Duration = samples.Length / (float)rate;
        if (Duration > 120)
            throw new ArgumentException("Mouth audio must be at most 120 seconds.");
        degreesPerSecond = Mathf.Min(50, joint.maximumSpeed / joint.hardwareSpeedScale);
        joint.Validate(Closed, degreesPerSecond);
        int count = Mathf.CeilToInt(Duration / Step) + 1;
        var levels = new float[count];
        for (int n = 0; n < count - 1; n++)
        {
            int first = Mathf.Min(samples.Length, Mathf.RoundToInt(n * Step * rate));
            int last = Mathf.Min(samples.Length, Mathf.RoundToInt((n + 1) * Step * rate));
            double sum = 0;
            for (int i = first; i < last; i++)
            {
                if (!CommUJointProfile.Finite(samples[i]))
                    throw new ArgumentException("Invalid audio sample for mouth motion.");
                sum += samples[i] * (double)samples[i];
            }
            levels[n] = (float)Math.Sqrt(sum / Math.Max(1, last - first));
        }
        angles = new float[count];
        angles[0] = Closed;
        float peak = Mathf.Min(joint.TestRange.y, Closed + 20);
        for (int i = 1; i < count; i++)
        {
            float target = Mathf.Lerp(Closed, peak, Mathf.Clamp01((levels[i - 1] - .01f) / .09f));
            angles[i] = Mathf.MoveTowards(angles[i - 1], target, degreesPerSecond * Step);
        }
        // Leave enough time to close within the calibrated speed, including at the last frame.
        for (int i = count - 1; i >= 0; i--)
            angles[i] =
                Mathf.Min(angles[i], Closed + degreesPerSecond * Mathf.Max(0, Duration - i * Step));
    }

    public float Angle(float time)
    {
        if (time >= Duration)
            return Closed;
        float index = Mathf.Clamp(time / Step, 0, angles.Length - 1);
        int first = Mathf.FloorToInt(index);
        int next = Mathf.Min(first + 1, angles.Length - 1);
        float end = Mathf.Min(next * Step, Duration);
        float blend =
            end > first * Step ? (Mathf.Max(0, time) - first * Step) / (end - first * Step) : 0;
        return Mathf.Lerp(angles[first], angles[next], blend);
    }

    public float TravelTime(float position)
    {
        float target = Angle(position);
        var range = joint.TestRange;
        return Mathf.Max(Mathf.Abs(target - range.x), Mathf.Abs(target - range.y)) /
                   degreesPerSecond +
               .2f;
    }
    public float UnityAngle(float time) => joint.ToUnity(Angle(time));

    public BodyPoseCommand Preparation(BodyPoseCommand body,
                                       float time) => Append(body, Angle(time), CommandSpeed);
    public BodyPoseCommand CloseCommand => Append(null, Closed, CommandSpeed);

    public BodyPoseCommand Segment(BodyPoseCommand body, float from, float to)
    {
        float difference = Mathf.Abs(Angle(to) - Angle(from));
        if (difference < .00001f)
            return body;
        float desired = Mathf.Min(degreesPerSecond, difference / (to - from));
        joint.Validate(Angle(to), desired);
        return Append(body, Angle(to), joint.CommandSpeed(desired));
    }

    private static BodyPoseCommand Append(BodyPoseCommand body, float angle, float speed)
    {
        var ids = body == null ? new List<int>() : new List<int>(body.Joints);
        var targets = body == null ? new List<float>() : new List<float>(body.Angles);
        var speeds = body == null ? new List<float>() : new List<float>(body.Speeds);
        ids.Add(13);
        targets.Add(angle);
        speeds.Add(speed);
        return new BodyPoseCommand(ids.ToArray(), targets.ToArray(), speeds.ToArray());
    }
}
}
