using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
public static class DirectIkSetup
{
    [MenuItem("CommU/Direct IK/Open Comparison")]
    public static void Open()
    {
        if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var preview=new GameObject("Direct IK Comparison").AddComponent<DirectIkComparison>();
        preview.robotPrefab=AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");
        EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(),"Assets/Scenes/DirectIkComparison.unity");
        Selection.activeGameObject=preview.gameObject;
        Debug.Log("Direct IK comparison ready. Press Play. Quiet / Typical / Active buttons switch clips.");
    }
    [MenuItem("CommU/Direct IK/Open Arms Only Comparison")]
    public static void OpenArmsOnly()
    {
        if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var preview=new GameObject("Arms Only IK Comparison").AddComponent<DirectIkComparison>();
        preview.robotPrefab=AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");
        preview.armsOnly=true;
        preview.dataFolder="outputs/ace_retargeting/direct_ik_arms_only_20261207";
        EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(),"Assets/Scenes/DirectIkArmsOnlyComparison.unity");
        Selection.activeGameObject=preview.gameObject;
        Debug.Log("Arms-only IK comparison ready. Press Play. Torso and head remain neutral.");
    }
}
