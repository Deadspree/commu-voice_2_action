using System.IO;
using CommU.Hardware;
using CommU.JointCheck;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class CommUJointCheckSetup
{
    public const string ScenePath = "Assets/Scenes/CommUJointCheck.unity";

    private static void AllowDevelopmentHttp()
    {
        if (PlayerSettings.insecureHttpOption == InsecureHttpOption.NotAllowed)
        {
            PlayerSettings.insecureHttpOption = InsecureHttpOption.DevelopmentOnly;
            Debug.Log("Joint check: HTTP enabled for Editor/development use.");
        }
    }

    public static CommUJointCheck Build()
    {
        AllowDevelopmentHttp();
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");
        if (!prefab)
            throw new FileNotFoundException("CommU prefab is missing.");
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var check = new GameObject("CommU simulation and hardware joint check")
                        .AddComponent<CommUJointCheck>();
        check.robotPrefab = prefab;
        check.hardwareProfile = AssetDatabase.LoadAssetAtPath<CommUHardwareProfile>(
            "Assets/CommU/Hardware/Config/Commu094.asset");
        check.joints = check.hardwareProfile
                           ? check.hardwareProfile.CopyJoints()
                           : CommUJointProfile.CreateDefaults(
                                 prefab.GetComponentInChildren<CS_TestRotateBones>());
        Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(check.gameObject.scene, ScenePath);
        AssetDatabase.SaveAssets();
        return check;
    }

    [MenuItem("CommU/Hardware/Open Joint Check")]
    public static void Open()
    {
        if (EditorApplication.isPlaying)
        {
            Debug.Log("Stop Play before opening the joint-check scene.");
            return;
        }
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
            return;
        AllowDevelopmentHttp();
        if (File.Exists(ScenePath))
            EditorSceneManager.OpenScene(ScenePath);
        else
            Build();
        Debug.Log("Joint-check scene ready. Press Play; hardware output starts disabled.");
    }
}
