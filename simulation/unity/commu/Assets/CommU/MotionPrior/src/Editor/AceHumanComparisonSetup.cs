using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
public static class AceHumanComparisonSetup
{
    const string ScenePath="Assets/Scenes/AceHumanComparison.unity";
    static MotionPriorRig Rig(string name,float x)
    {
        var prefab=AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");if(!prefab)throw new FileNotFoundException("CommU prefab missing");
        var go=(GameObject)PrefabUtility.InstantiatePrefab(prefab);go.name=name;go.transform.position=new Vector3(x,0,0);var rig=go.AddComponent<MotionPriorRig>();rig.Setup();return rig;
    }
    public static AceHumanComparison Build(string scenePath=ScenePath)
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var p=new GameObject("ACE human best last comparison").AddComponent<AceHumanComparison>();p.bestRig=Rig("GAN best CommU",0);p.lastRig=Rig("GAN last CommU",14);
        p.originalHumanSuitePath="outputs/ace_retargeting/gan_20261123T061338Z/human_comparison_v1/comparison_suite.json";
        p.halfHumanSuitePath="outputs/ace_retargeting/gan_20261123T061338Z/human_speed_v1/half/comparison_suite.json";
        p.quarterHumanSuitePath="outputs/ace_retargeting/gan_20261123T061338Z/human_speed_v1/quarter/comparison_suite.json";
        p.suitePath=p.halfHumanSuitePath;
        var cam=new GameObject("Comparison camera").AddComponent<Camera>();cam.tag="MainCamera";cam.transform.position=new Vector3(0,7,-45);cam.transform.LookAt(new Vector3(0,7,0));cam.orthographic=true;cam.orthographicSize=12;cam.backgroundColor=new Color(.85f,.88f,.91f);cam.clearFlags=CameraClearFlags.SolidColor;p.view=cam;
        var light=new GameObject("Comparison light").AddComponent<Light>();light.type=LightType.Directional;light.intensity=1.2f;light.transform.rotation=Quaternion.Euler(45,35,0);RenderSettings.ambientLight=new Color(.65f,.65f,.65f);
        Directory.CreateDirectory("Assets/Scenes");EditorSceneManager.SaveScene(p.gameObject.scene,scenePath);AssetDatabase.SaveAssets();return p;
    }
    [MenuItem("CommU/ACE/Open human vs GAN comparison")]
    public static void Open(){if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;if(File.Exists(ScenePath))EditorSceneManager.OpenScene(ScenePath);else Build();}
    public static void BuildScene(){Build();Debug.Log("ACE_HUMAN_SCENE_OK");}
    static void SetHumanSpeedTestPaths(AceHumanComparison p)
    {
        string source=Environment.GetEnvironmentVariable("COMMU_MOTION_PRIOR_COMPARISON");string dir=Path.GetDirectoryName(source);string leaf=Path.GetFileName(dir);
        string root=leaf=="half"||leaf=="quarter"?Path.GetDirectoryName(Path.GetDirectoryName(dir)):Path.GetDirectoryName(dir);
        p.originalHumanSuitePath=Path.Combine(root,"human_comparison_v1/comparison_suite.json");p.halfHumanSuitePath=Path.Combine(root,"human_speed_v1/half/comparison_suite.json");p.quarterHumanSuitePath=Path.Combine(root,"human_speed_v1/quarter/comparison_suite.json");p.suitePath=p.halfHumanSuitePath;p.humanSpeedMode=1;
    }
    public static void ValidateHumanSpeeds()
    {
        var p=Build();SetHumanSpeedTestPaths(p);var speeds=new[]{1f,.5f,.25f};
        for(int mode=0;mode<3;mode++)
        {
            p.SelectHumanSpeed(mode);p.MeasureAll();float effective=p.Suite.humanSpeed>0?p.Suite.humanSpeed:1;
            if(Math.Abs(effective-speeds[mode])>1e-6)throw new Exception("Wrong input speed");
            for(int i=0;i<p.Suite.clips.Length;i++)
            {
                p.SelectClip(i);p.ApplyTime(1000);float duration=10/speeds[mode];if(Math.Abs(p.Position-duration)>1e-4)throw new Exception("Wrong stretched duration");
                if(p.Metrics.best.initialReplayError>1e-4||p.Metrics.last.initialReplayError>1e-4)throw new Exception("Different initial robot pose");
                if(double.IsNaN(p.Metrics.last.appliedFeatureNorm)||double.IsInfinity(p.Metrics.last.appliedFeatureNorm))throw new Exception("Nonfinite geometry metrics");
                Debug.Log("ACE_SPEED_CLIP_OK speed="+speeds[mode]+" clip="+i+" frames="+p.Suite.clips[i].frames);
            }
        }
        Debug.Log("ACE_HUMAN_SPEEDS_OK variants=3 clips=9");EditorApplication.Exit(0);
    }
    public static void ValidateHumanSpeedPlay()
    {
        var p=Build();SetHumanSpeedTestPaths(p);EditorSceneManager.SaveScene(p.gameObject.scene,ScenePath);SessionState.SetBool("CommU.ACE.SlowCheck",true);EditorApplication.isPlaying=true;
    }
    static int slowTicks,slowStage;
    [InitializeOnLoadMethod]static void RegisterSlowCheck(){EditorApplication.update+=SlowCheck;}
    static void SlowCheck()
    {
        if(!SessionState.GetBool("CommU.ACE.SlowCheck",false)||!EditorApplication.isPlaying||EditorApplication.isCompiling)return;
        try
        {
            if(++slowTicks<30)return;var p=UnityEngine.Object.FindAnyObjectByType<AceHumanComparison>();if(!p||p.Suite==null||p.Suite.humanSpeed!=.5f&&slowStage==0)throw new Exception("Default half-speed load failed");
            if(slowStage==0){p.SelectHumanSpeed(0);p.SelectHumanSpeed(2);p.SelectHumanSpeed(1);p.SelectClip(2);p.ApplyTime(4);slowTicks=0;slowStage=1;return;}
            string preview=Environment.GetEnvironmentVariable("COMMU_PRIOR_TESTBENCH_PREVIEW");
            if(slowStage==1){if(!string.IsNullOrEmpty(preview))ScreenCapture.CaptureScreenshot(preview);slowStage=2;slowTicks=0;return;}
            if(!string.IsNullOrEmpty(preview)&&!File.Exists(preview)){if(slowTicks>300)throw new Exception("Speed UI capture timeout");return;}
            SessionState.SetBool("CommU.ACE.SlowCheck",false);Debug.Log("ACE_HUMAN_SPEED_PLAY_OK");EditorApplication.Exit(0);
        }
        catch(Exception e){SessionState.SetBool("CommU.ACE.SlowCheck",false);Debug.LogException(e);EditorApplication.Exit(1);}
    }
    public static void Validate()
    {
        var p=Build();p.suitePath=Environment.GetEnvironmentVariable("COMMU_MOTION_PRIOR_COMPARISON");p.Load();p.MeasureAll();
        for(int i=0;i<p.Suite.clips.Length;i++)
        {
            p.SelectClip(i);var r=p.Metrics;
            if(r.best.initialReplayError>1e-4||r.last.initialReplayError>1e-4||double.IsNaN(r.best.appliedFeatureNorm)||double.IsInfinity(r.last.appliedFeatureNorm))throw new Exception("Geometry measurement invalid");
            p.ApplyTime(5);if(Math.Abs(p.Position-5)>1e-5)throw new Exception("Scrubbing failed");p.ApplyTime(0);
            Debug.Log("ACE_HUMAN_CLIP_OK "+i+" "+JsonUtility.ToJson(r));
        }
        string preview=Environment.GetEnvironmentVariable("COMMU_PRIOR_TESTBENCH_PREVIEW");
        if(!string.IsNullOrEmpty(preview))
        {
            p.SelectClip(2);p.ApplyTime(4);var rt=new RenderTexture(1500,700,24);p.view.targetTexture=rt;p.view.orthographicSize=11;p.view.Render();RenderTexture.active=rt;
            var texture=new Texture2D(1500,700,TextureFormat.RGB24,false);texture.ReadPixels(new Rect(0,0,1500,700),0,0);texture.Apply();File.WriteAllBytes(preview,texture.EncodeToPNG());p.view.targetTexture=null;RenderTexture.active=null;UnityEngine.Object.DestroyImmediate(texture);UnityEngine.Object.DestroyImmediate(rt);
        }
        Debug.Log("ACE_HUMAN_COMPARISON_OK clips="+p.Suite.clips.Length);EditorApplication.Exit(0);
    }
    public static void ValidatePlayMode()
    {
        var p=Build();p.suitePath=Environment.GetEnvironmentVariable("COMMU_MOTION_PRIOR_COMPARISON");EditorSceneManager.SaveScene(p.gameObject.scene,ScenePath);SessionState.SetBool("CommU.ACE.PlayCheck",true);EditorApplication.isPlaying=true;
    }
    static int ticks,stage;
    [InitializeOnLoadMethod]static void Register(){EditorApplication.update+=PlayCheck;}
    static void PlayCheck()
    {
        if(!SessionState.GetBool("CommU.ACE.PlayCheck",false)||!EditorApplication.isPlaying||EditorApplication.isCompiling)return;
        try
        {
            if(++ticks<30)return;var p=UnityEngine.Object.FindAnyObjectByType<AceHumanComparison>();if(!p||p.Suite==null)throw new Exception("Automatic comparison load failed");
            if(stage==0){p.SelectClip(2);p.ApplyTime(4);ticks=0;stage=1;return;}
            string preview=Environment.GetEnvironmentVariable("COMMU_PRIOR_TESTBENCH_PREVIEW");
            if(stage==1){if(!string.IsNullOrEmpty(preview))ScreenCapture.CaptureScreenshot(preview);stage=2;ticks=0;return;}
            if(!string.IsNullOrEmpty(preview)&&!File.Exists(preview)){if(ticks>300)throw new Exception("Game capture timeout");return;}
            SessionState.SetBool("CommU.ACE.PlayCheck",false);Debug.Log("ACE_HUMAN_PLAY_OK");EditorApplication.Exit(0);
        }
        catch(Exception e){SessionState.SetBool("CommU.ACE.PlayCheck",false);Debug.LogException(e);EditorApplication.Exit(1);}
    }
}
