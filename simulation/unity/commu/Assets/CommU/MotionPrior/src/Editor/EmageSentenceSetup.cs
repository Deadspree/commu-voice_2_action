using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
public static class EmageSentenceSetup
{
    public const string ScenePath = "Assets/Scenes/EmageSentence.unity";
    public static EmageSentencePlayer Build()
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var player = new GameObject("EMAGE Sentence to CommU").AddComponent<EmageSentencePlayer>();
        player.robotPrefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");
        if (!player.robotPrefab)
            throw new FileNotFoundException("CommU prefab is missing");
        Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(player.gameObject.scene, ScenePath);
        AssetDatabase.SaveAssets();
        return player;
    }
    [MenuItem("CommU/EMAGE/Open Sentence to Motion")]
    public static void Open()
    {
        if (EditorApplication.isPlaying)
        {
            Debug.Log("Stop Play before opening the EMAGE scene.");
            return;
        }
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
            return;
        if (File.Exists(ScenePath))
            EditorSceneManager.OpenScene(ScenePath);
        else
            Build();
        Debug.Log(
            "EMAGE sentence scene ready. Press Play, enter a sentence, then Generate & Play.");
    }
}
