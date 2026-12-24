using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
public static class AceReversalSetup
{
    const string ScenePath="Assets/Scenes/AceReversalComparison.unity";
    static MotionPriorRig Rig(string name,float x)
    {
        var prefab=AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");if(!prefab)throw new FileNotFoundException("CommU prefab missing");
        var o=(GameObject)PrefabUtility.InstantiatePrefab(prefab);o.name=name;o.transform.position=new Vector3(x,0,0);var r=o.AddComponent<MotionPriorRig>();r.Setup();return r;
    }
    public static AceHumanComparison Build()
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var p=new GameObject("Active reversal GAN vs latent search").AddComponent<AceHumanComparison>();p.bestRig=Rig("GAN last.pt",0);p.lastRig=Rig("Frozen prior latent search",14);p.clipIndex=0;p.speed=.5f;
        p.speedOnlySuitePath="outputs/ace_retargeting/gan_20261123T061338Z/reversal_v4/comparison_suite.json";
        p.accelerationSuitePath="outputs/ace_retargeting/gan_20261123T061338Z/reversal_v5/comparison_suite.json";
        p.suitePath=p.accelerationSuitePath;
        var camera=new GameObject("Reversal camera").AddComponent<Camera>();camera.tag="MainCamera";camera.transform.position=new Vector3(0,7,-45);camera.transform.LookAt(new Vector3(0,7,0));camera.orthographic=true;camera.orthographicSize=12;camera.backgroundColor=new Color(.85f,.88f,.91f);camera.clearFlags=CameraClearFlags.SolidColor;p.view=camera;
        var light=new GameObject("Reversal light").AddComponent<Light>();light.type=LightType.Directional;light.intensity=1.2f;light.transform.rotation=Quaternion.Euler(45,35,0);RenderSettings.ambientLight=new Color(.65f,.65f,.65f);
        EditorSceneManager.SaveScene(p.gameObject.scene,ScenePath);AssetDatabase.SaveAssets();return p;
    }
    [MenuItem("CommU/ACE/Open Active reversal test")]
    public static void Open(){if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;if(File.Exists(ScenePath))EditorSceneManager.OpenScene(ScenePath);else Build();}
    public static void BuildScene(){Build();Debug.Log("ACE_REVERSAL_SCENE_OK");}
    public static void Validate()
    {
        var p=Build();SetTestPaths(p);
        for(int mode=0;mode<2;mode++){
        p.SelectConstraintMode(mode);p.MeasureAll();
        for(int i=0;i<p.Suite.clips.Length;i++)
        {
            p.SelectClip(i);var r=p.Metrics;if(Math.Abs(r.best.initialReplayError-r.last.initialReplayError)>1e-5)throw new Exception("Initial applied geometries differ");
            if(double.IsNaN(r.last.targetTrackingError)||r.last.postSamples!=36)throw new Exception("Invalid post-switch metrics");
            var d=p.Suite.clips[i];if(d.searchFeasible&&(r.last.postRawLimitFrames!=0||r.last.postSpeedViolationTransitions!=0||(d.hasAccelerationCheck&&r.last.postAccelerationViolationTransitions!=0)))throw new Exception("Search violates constraints in Unity: "+i);
            p.ApplyTime(.2f);p.ApplyTime(.8f);if(Math.Abs(p.Position-.8)>1e-5)throw new Exception("Scrubbing failed");
            Debug.Log("ACE_REVERSAL_CASE_OK mode="+mode+" case="+i+" "+JsonUtility.ToJson(r));
        }
        }
        string preview=Environment.GetEnvironmentVariable("COMMU_PRIOR_TESTBENCH_PREVIEW");
        if(!string.IsNullOrEmpty(preview))
        {
            p.SelectClip(2);p.ApplyTime(.8f);var rt=new RenderTexture(1500,700,24);p.view.targetTexture=rt;p.view.rect=new Rect(0,0,1,1);p.view.orthographicSize=11;p.view.Render();RenderTexture.active=rt;var texture=new Texture2D(1500,700,TextureFormat.RGB24,false);texture.ReadPixels(new Rect(0,0,1500,700),0,0);texture.Apply();File.WriteAllBytes(preview,texture.EncodeToPNG());p.view.targetTexture=null;RenderTexture.active=null;UnityEngine.Object.DestroyImmediate(texture);UnityEngine.Object.DestroyImmediate(rt);
        }
        Debug.Log("ACE_REVERSAL_OK cases="+(p.Suite.clips.Length*2));EditorApplication.Exit(0);
    }
    static void SetTestPaths(AceHumanComparison p)
    {
        string source=Environment.GetEnvironmentVariable("COMMU_MOTION_PRIOR_COMPARISON");string parent=Path.GetDirectoryName(Path.GetDirectoryName(source));p.speedOnlySuitePath=Path.Combine(parent,"reversal_v4/comparison_suite.json");p.accelerationSuitePath=Path.Combine(parent,"reversal_v5/comparison_suite.json");p.suitePath=p.accelerationSuitePath;
    }
    public static void ValidatePlayMode()
    {
        var p=Build();SetTestPaths(p);EditorSceneManager.SaveScene(p.gameObject.scene,ScenePath);SessionState.SetBool("CommU.Reversal.PlayCheck",true);EditorApplication.isPlaying=true;
    }
    static int ticks,stage;
    [InitializeOnLoadMethod]static void Register(){EditorApplication.update+=PlayCheck;}
    static void PlayCheck()
    {
        if(!SessionState.GetBool("CommU.Reversal.PlayCheck",false)||!EditorApplication.isPlaying||EditorApplication.isCompiling)return;
        try
        {
            if(++ticks<30)return;var p=UnityEngine.Object.FindAnyObjectByType<AceHumanComparison>();if(!p||p.Suite==null)throw new Exception("Automatic reversal load failed");
            if(stage==0){var initial=p.Suite.clips[p.clipIndex].initialRobotState;for(int j=0;j<9;j++)if(Math.Abs(p.bestRig.controller.JointAngles[j]-CS_JointLimitDefinition.ClampGoal(j,initial[j]*Mathf.Rad2Deg))>.01f)throw new Exception("Controller reset after comparison initialization");p.SelectConstraintMode(0);p.SelectConstraintMode(1);p.SelectClip(2);p.ApplyTime(.8f);ticks=0;stage=1;return;}
            string preview=Environment.GetEnvironmentVariable("COMMU_PRIOR_TESTBENCH_PREVIEW");
            if(stage==1){if(!string.IsNullOrEmpty(preview))ScreenCapture.CaptureScreenshot(preview);stage=2;ticks=0;return;}
            if(!string.IsNullOrEmpty(preview)&&!File.Exists(preview)){if(ticks>300)throw new Exception("Game capture timeout");return;}
            SessionState.SetBool("CommU.Reversal.PlayCheck",false);Debug.Log("ACE_REVERSAL_PLAY_OK");EditorApplication.Exit(0);
        }
        catch(Exception e){SessionState.SetBool("CommU.Reversal.PlayCheck",false);Debug.LogException(e);EditorApplication.Exit(1);}
    }
}
