using System;
using UnityEngine;

namespace CommU.JointCheck
{
[Serializable]
public sealed class CommUJointProfile
{
    public int hardwareId;
    public string jointName;
    public int unityIndex;
    public string boneAxis;
    public float minimum;
    public float maximum;
    public float maximumSpeed;
    public float startupAngle;
    public float direction = 1;
    public float offset;
    public float hardwareSpeedScale = 1;

    public float ToUnity(float hardwareAngle) => (hardwareAngle + offset) * direction;

    public float ToHardware(float unityAngle) => unityAngle / direction - offset;

    public float CommandSpeed(float desiredSpeed)
    {
        if (!Finite(desiredSpeed) || desiredSpeed <= 0 || !Finite(hardwareSpeedScale) ||
            hardwareSpeedScale <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(desiredSpeed),
                "Desired speed and hardware speed scale must be finite and positive.");
        float command = desiredSpeed * hardwareSpeedScale;
        if (!Finite(command) || command <= 0 || command > maximumSpeed)
            throw new ArgumentOutOfRangeException(
                nameof(desiredSpeed),
                $"Hardware {hardwareId}: scaled command {command} exceeds the valid >0 to {maximumSpeed} range. Lower the desired speed or scale.");
        return command;
    }

    public Vector2 TestRange
    {
        get {
            ValidateMapping();
            var limit = CS_JointLimitDefinition.DefaultLimits[unityIndex];
            float a = limit.Min / direction - offset;
            float b = limit.Max / direction - offset;
            return new Vector2(Mathf.Max(minimum, Mathf.Min(a, b)),
                               Mathf.Min(maximum, Mathf.Max(a, b)));
        }
    }

    public void Validate(float angle, float speed)
    {
        ValidateMapping();
        if (!Finite(angle) || angle < minimum || angle > maximum)
            throw new ArgumentOutOfRangeException(
                nameof(angle),
                $"Hardware {hardwareId}: target must be {minimum} to {maximum} degrees.");
        CommandSpeed(speed);
        var range = TestRange;
        if (angle < range.x - .0001f || angle > range.y + .0001f)
            throw new ArgumentOutOfRangeException(
                nameof(angle),
                $"Unity would clamp hardware {hardwareId}. Shared test range: {range.x:F1} to {range.y:F1}.");
    }

    public void ValidateMapping()
    {
        if (!CS_JointLimitDefinition.IsValidIndex(unityIndex) || !Finite(direction) ||
            Mathf.Abs(Mathf.Abs(direction) - 1) > .0001f || !Finite(offset) || !Finite(minimum) ||
            !Finite(maximum) || minimum > maximum || !Finite(maximumSpeed) || maximumSpeed <= 0 ||
            !Finite(hardwareSpeedScale) || hardwareSpeedScale <= 0)
            throw new InvalidOperationException($"Invalid mapping for hardware {hardwareId}.");
    }

    public static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

    public static CommUJointProfile[] CreateDefaults(CS_TestRotateBones controller)
    {
        // Torso channels are mapped by the controller's actual Euler axes:
        // Unity index 0 drives X/pitch despite its BodyYaw enum label; index 1 drives Y/yaw.
        // Arm/eye side assignments follow physical comparison on this robot;
        // the supplied manual's left/right labels were reversed for these IDs.
        int[] indices = { 0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 10, 11, 12, 13 };
        string[] names = { "Waist pitch",
                           "Waist yaw",
                           "Right shoulder pitch",
                           "Right shoulder roll",
                           "Left shoulder pitch",
                           "Left shoulder roll",
                           "Head pitch",
                           "Head roll",
                           "Head yaw",
                           "Eyes pitch",
                           "Right eye yaw",
                           "Left eye yaw",
                           "Eyelid",
                           "Mouth" };
        string[] axes = { "Body_C X",  "Body_C Y",  "Arm_R_C X",      "Arm_R_C Z", "Arm_L_C X",
                          "Arm_L_C Z", "Face_C X",  "Face_C Z",       "Face_C Y",  "Both eyes X",
                          "Eye_R_C Y", "Eye_L_C Y", "Both eyelids X", "Mouth_C X" };
        float[] minima = { -15, -67, -100, -45, -100, -30, -20, -15, -85, -22, -35, -20, -3, 0 };
        float[] maxima = { 15, 67, 100, 30, 100, 45, 25, 15, 85, 22, 20, 35, 25, 50 };
        float[] speeds = { 30, 30, 100, 100, 100, 100, 50, 50, 50, 50, 100, 100, 50, 50 };
        float[] startup = { 0, 0, -90, 0, -90, 0, 0, 0, 0, 0, 0, 0, 1, 0 };
        var result = new CommUJointProfile[14];
        for (int i = 0; i < result.Length; i++)
        {
            int u = indices[i];
            float sign =
                controller && controller.JointInverse.Length == 14 ? controller.JointInverse[u] : 1;
            if (Mathf.Abs(sign) != 1)
                sign = 1;
            result[i] =
                new CommUJointProfile { hardwareId = i,
                                        jointName = names[i],
                                        unityIndex = u,
                                        boneAxis = axes[i],
                                        minimum = minima[i],
                                        maximum = maxima[i],
                                        maximumSpeed = speeds[i],
                                        startupAngle = startup[i],
                                        direction = sign,
                                        offset = controller && controller.JointOffset.Length == 14
                                                     ? controller.JointOffset[u]
                                                     : 0 };
        }
        return result;
    }
}
}
