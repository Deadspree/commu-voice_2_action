using System;
using CommU.JointCheck;
using UnityEngine;

namespace CommU.Hardware
{
[CreateAssetMenu(menuName = "CommU/Hardware profile")]
public sealed class CommUHardwareProfile : ScriptableObject
{
    public string robotAddress = "http://10.0.1.243:11920";
    public string sshUser = "root";
    public string sshControlPath = "";
    [Range(-.25f, .25f)]
    public float speakerStartAdjustment;
    public CommUJointProfile[] joints;

    public CommUJointProfile[] CopyJoints()
    {
        Validate(joints);
        // A Play session must never edit the saved calibration asset.
        var copy = new CommUJointProfile[joints.Length];
        for (int i = 0; i < copy.Length; i++)
            copy[i] = JsonUtility.FromJson<CommUJointProfile>(JsonUtility.ToJson(joints[i]));
        return copy;
    }

    public static void Validate(CommUJointProfile[] values)
    {
        if (values == null || values.Length != 14)
            throw new InvalidOperationException(
                "Exactly 14 calibrated hardware joints are required.");
        var seen = new bool[14];
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] == null || values[i].hardwareId != i)
                throw new InvalidOperationException("Hardware profiles must be ordered by ID.");
            values[i].ValidateMapping();
            int channel = values[i].unityIndex;
            if (seen[channel] || (i < 9) != (channel < 9))
                throw new InvalidOperationException(
                    "Invalid body/facial hardware channel mapping.");
            seen[channel] = true;
        }
    }
}
}
