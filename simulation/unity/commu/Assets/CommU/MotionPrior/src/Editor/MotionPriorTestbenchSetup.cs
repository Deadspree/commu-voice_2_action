using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class MotionPriorTestbenchSetup
{
    const string ScenePath="Assets/Scenes/MotionPriorTestbench.unity";
    static MotionPriorRig Rig(string name,float x)
    {
        var prefab=AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");
        if(!prefab)throw new FileNotFoundException("CommU prefab missing");
        var obj=(GameObject)PrefabUtility.InstantiatePrefab(prefab);obj.name=name;obj.transform.position=new Vector3(x,0,0);
        var rig=obj.AddComponent<MotionPriorRig>();rig.Setup();return rig;
    }
    public static MotionPriorTestbench Build()
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var p=new GameObject("Motion prior testbench").AddComponent<MotionPriorTestbench>();
        p.generatedA=Rig("Generated A",-13);p.referenceRig=Rig("Initial or goal pose",0);p.generatedB=Rig("Generated B",13);
        var cam=new GameObject("Testbench camera").AddComponent<Camera>();cam.tag="MainCamera";
        cam.transform.position=new Vector3(0,7,-40);cam.transform.LookAt(new Vector3(0,7,0));cam.orthographic=true;cam.orthographicSize=14;
        cam.backgroundColor=new Color(.85f,.88f,.91f);cam.clearFlags=CameraClearFlags.SolidColor;p.view=cam;
        var light=new GameObject("Testbench light").AddComponent<Light>();light.type=LightType.Directional;light.intensity=1.2f;light.transform.rotation=Quaternion.Euler(45,35,0);
        RenderSettings.ambientLight=new Color(.65f,.65f,.65f);
        Directory.CreateDirectory("Assets/Scenes");EditorSceneManager.SaveScene(p.gameObject.scene,ScenePath);AssetDatabase.SaveAssets();return p;
    }
    [MenuItem("CommU/Motion Prior/Open prior testbench")]
    public static void Open()
    {
        if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;
        if(File.Exists(ScenePath))EditorSceneManager.OpenScene(ScenePath);else Build();
    }
    public static void BuildScene() {Build();Debug.Log("MOTION_PRIOR_TESTBENCH_SCENE_OK");}
    static void Check(bool condition,string text) {if(!condition)throw new Exception(text);}
    public static void Validate()
    {
        var p=Build();p.suitePath=Environment.GetEnvironmentVariable("COMMU_MOTION_PRIOR_COMPARISON");p.Load();
        var report=p.MeasureAll();Check(report.cases.Length==p.Suite.cases.Length,"All cases measured");
        double maxInitial=0;
        for(int i=0;i<report.cases.Length;i++)
        {
            var actual=report.cases[i];var expected=p.Suite.cases[i];
            Check(actual.frames==expected.completedSteps+1,"Frame counts");
            Check(actual.rawLimitFrames==expected.stats.rawLimitFrames,"Raw limit count mismatch: "+expected.id);
            Check(actual.appliedSpeedViolationTransitions==expected.stats.appliedSpeedViolationTransitions,"Speed count mismatch: "+expected.id);
            Check(actual.initialGeometryError<1e-4,"Initial state/FK frame mismatch: "+expected.id);
            Check(actual.initialOrientationErrorDegrees<.1,"Initial quaternion basis mismatch: "+expected.id);
            maxInitial=Math.Max(maxInitial,actual.initialGeometryError);
        }
        for(int mode=0;mode<3;mode++)
        {
            p.mode=mode;p.Select();p.ApplyTime(2.5f);Check(Math.Abs(p.Position-2.5)<1e-5,"Scrubbing failed");
            p.ApplyTime(100);p.ApplyTime(0);
        }
        // Save an actual-rig camera preview for visual QA (separate from the Game GUI).
        string preview=Environment.GetEnvironmentVariable("COMMU_PRIOR_TESTBENCH_PREVIEW");
        if(!string.IsNullOrEmpty(preview))
        {
            p.mode=1;p.goalIndex=2;p.Select();p.ApplyTime(3);
            var rt=new RenderTexture(1400,650,24);p.view.targetTexture=rt;p.view.rect=new Rect(0,0,1,1);p.view.orthographicSize=11;
            p.view.Render();RenderTexture.active=rt;var texture=new Texture2D(1400,650,TextureFormat.RGB24,false);texture.ReadPixels(new Rect(0,0,1400,650),0,0);texture.Apply();File.WriteAllBytes(preview,texture.EncodeToPNG());
            p.view.targetTexture=null;RenderTexture.active=null;UnityEngine.Object.DestroyImmediate(texture);UnityEngine.Object.DestroyImmediate(rt);
        }
        Debug.Log("MOTION_PRIOR_TESTBENCH_OK cases="+report.cases.Length+" maxInitialGeometryError="+maxInitial);
        EditorApplication.Exit(0);
    }
    // Optional batch Play-mode check, including the Game GUI. Requires graphics.
    // SessionState survives the domain reload; it is set only by this entry point.
    public static void ValidatePlayMode()
    {
        var p=Build();p.suitePath=Environment.GetEnvironmentVariable("COMMU_MOTION_PRIOR_COMPARISON");
        EditorSceneManager.SaveScene(p.gameObject.scene,ScenePath);
        SessionState.SetBool("CommUPriorProbe.PlayCheck",true);EditorApplication.isPlaying=true;
    }
    static int playTicks,captureStage;
    [InitializeOnLoadMethod] static void RegisterPlayCheck()
    {
        EditorApplication.update+=PlayCheck;
    }
    static void PlayCheck()
    {
        if(!SessionState.GetBool("CommUPriorProbe.PlayCheck",false)||!EditorApplication.isPlaying||EditorApplication.isCompiling)return;
        try
        {
            if(++playTicks<30)return;
            var p=UnityEngine.Object.FindAnyObjectByType<MotionPriorTestbench>();
            Check(p&&p.Suite!=null,"Automatic Play-mode suite load failed");
            if(captureStage==0)
            {
                p.mode=1;p.goalIndex=0;p.Select();p.ApplyTime(2.5f);p.showTrails=true;
                Screen.SetResolution(1500,1000,false);captureStage=1;playTicks=0;return;
            }
            string preview=Environment.GetEnvironmentVariable("COMMU_PRIOR_TESTBENCH_PREVIEW");
            if(captureStage==1)
            {
                Check(Math.Abs(p.Position-2.5)<1e-5,"Play-mode scrubbing failed");
                if(!string.IsNullOrEmpty(preview))ScreenCapture.CaptureScreenshot(preview);
                captureStage=2;playTicks=0;return;
            }
            if(!string.IsNullOrEmpty(preview)&&!File.Exists(preview)){if(playTicks>300)throw new Exception("Game screenshot timeout");return;}
            SessionState.SetBool("CommUPriorProbe.PlayCheck",false);
            Debug.Log("MOTION_PRIOR_TESTBENCH_PLAY_OK");EditorApplication.Exit(0);
        }
        catch(Exception e){SessionState.SetBool("CommUPriorProbe.PlayCheck",false);Debug.LogException(e);EditorApplication.Exit(1);}
    }
}
