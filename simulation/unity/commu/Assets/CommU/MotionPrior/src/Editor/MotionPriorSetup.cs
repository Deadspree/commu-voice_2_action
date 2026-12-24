using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class MotionPriorSetup
{
    const string SceneFolder="Assets/Scenes";
    static MotionPriorRig MakeRig(string name,Vector3 position)
    {
        var prefab=AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");
        if(!prefab) throw new FileNotFoundException("CommU prefab missing");
        var root=(GameObject)PrefabUtility.InstantiatePrefab(prefab);root.name=name;root.transform.position=position;
        var rig=root.AddComponent<MotionPriorRig>();rig.Setup();return rig;
    }
    static void View(Vector3 center,bool side=false)
    {
        var cam=new GameObject(side ? "Side camera" : "Main Camera").AddComponent<Camera>();
        cam.transform.position=center+(side ? new Vector3(32,0,0) : new Vector3(0,0,32));cam.transform.LookAt(center);
        cam.orthographic=true;cam.orthographicSize=9;cam.clearFlags=CameraClearFlags.SolidColor;cam.backgroundColor=new Color(.85f,.88f,.91f);
        if(side) {cam.rect=new Rect(.75f,0,.25f,1);cam.depth=1;cam.orthographicSize=8;}
        else cam.rect=new Rect(0,0,.75f,1);
    }
    static Scene Build(bool evaluation)
    {
        var scene=EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        if(evaluation)
        {
            var player=new GameObject("Motion prior comparison").AddComponent<MotionPriorComparison>();
            player.recorded=MakeRig("Recorded CommU",new Vector3(7,0,0));player.reconstructed=MakeRig("Reconstructed CommU",new Vector3(-7,0,0));
            View(new Vector3(0,8,0));Camera.main?.gameObject.SetActive(true);
            foreach(var camera in UnityEngine.Object.FindObjectsByType<Camera>(FindObjectsSortMode.None)) camera.orthographicSize=15;
        }
        else
        {
            var collector=new GameObject("Motion prior collector").AddComponent<MotionPriorCollector>();collector.rig=MakeRig("Collection CommU",Vector3.zero);
            View(new Vector3(0,8,0));View(new Vector3(0,8,0),true);
        }
        var light=new GameObject("Motion prior light").AddComponent<Light>();light.type=LightType.Directional;light.intensity=1.2f;light.transform.rotation=Quaternion.Euler(45,35,0);
        RenderSettings.ambientLight=new Color(.65f,.65f,.65f);
        Directory.CreateDirectory(SceneFolder);
        string path=SceneFolder+(evaluation ? "/MotionPriorEvaluation.unity" : "/MotionPriorCollection.unity");
        EditorSceneManager.SaveScene(scene,path);return scene;
    }
    [MenuItem("CommU/Motion Prior/Open collection scene")]
    public static void OpenCollection() {Open(false);}
    [MenuItem("CommU/Motion Prior/Open evaluation scene")]
    public static void OpenEvaluation() {Open(true);}
    static void Open(bool evaluation)
    {
        if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        string path=SceneFolder+(evaluation ? "/MotionPriorEvaluation.unity" : "/MotionPriorCollection.unity");
        if(File.Exists(path)) EditorSceneManager.OpenScene(path);else Build(evaluation);
    }
    // Batch entry point used in an isolated copy, never changes an open user scene.
    public static void BuildScenes()
    {
        Build(true);Build(false);AssetDatabase.SaveAssets();Debug.Log("MOTION_PRIOR_SCENES_OK");
    }
    static void Check(bool condition,string message) {if(!condition) throw new Exception(message);}
    public static void Validate()
    {
        string output=Environment.GetEnvironmentVariable("COMMU_MOTION_PRIOR_VALIDATION_ROOT");
        if(string.IsNullOrEmpty(output)) throw new ArgumentException("Set COMMU_MOTION_PRIOR_VALIDATION_ROOT to a temporary output directory");
        BuildScenes();
        var collector=UnityEngine.Object.FindAnyObjectByType<MotionPriorCollector>();var rig=collector.rig;
        rig.controller.BeginExternalControl();var pose=new float[14];pose[0]=12;pose[1]=25;pose[2]=35;pose[4]=-20;pose[7]=7;rig.controller.ApplyExternalPose(pose);
        var p=rig.TorsoPosition;var r=rig.TorsoRotation;var endpoint=rig.LocalEndpoint(0);
        rig.transform.SetPositionAndRotation(new Vector3(4,-2,7),Quaternion.Euler(15,40,-10)*rig.transform.rotation);
        Check(Vector3.Distance(p,rig.TorsoPosition)<1e-4f && Quaternion.Angle(r,rig.TorsoRotation)<.05f,"Global frame invariance");
        Check(Vector3.Distance(endpoint,rig.LocalEndpoint(0))<1e-4f,"Endpoint global invariance");
        pose[0]=-12;pose[1]=-30;rig.controller.ApplyExternalPose(pose);
        Check(Vector3.Distance(endpoint,rig.LocalEndpoint(0))<1e-4f,"Rigid torso rotation must preserve torso-local endpoint");
        pose[4]=50;rig.controller.ApplyExternalPose(pose);Check(Vector3.Distance(endpoint,rig.LocalEndpoint(0))>.1f,"Independent arm must change endpoint");
        var head=rig.LocalEndpoint(2);var hand=rig.LocalEndpoint(0);pose[6]=10;rig.controller.ApplyExternalPose(pose);
        Check(Vector3.Distance(head,rig.LocalEndpoint(2))>.05f && Vector3.Distance(hand,rig.LocalEndpoint(0))<1e-4f,"Independent head motion");
        rig.controller.EndExternalControl();rig.transform.SetPositionAndRotation(Vector3.zero,Quaternion.Euler(0,180,0));
        collector.BeginSession(5000,output);collector.config.frameRate=60;while(collector.Running) collector.StepSample();collector.config.frameRate=30;Check(collector.Recorded==5000,"Pilot frame count");
        // Guard against a moving root, and leave its interrupted metadata incomplete.
        collector.BeginSession(10,Path.Combine(output,"base_guard"));rig.transform.position+=Vector3.right;
        bool stopped=false;try {collector.StepSample();} catch(InvalidOperationException) {stopped=true;}
        Check(stopped && !collector.Running,"Moving-base guard");
        // Determinism and finite-difference peak speeds for the actual generator.
        var cfg=new MotionPriorCollectionConfig();var a=new MotionPriorTrajectory(cfg,42);var b=new MotionPriorTrajectory(cfg,42);float[] last=null;
        for(int f=0;f<1500;f++)
        {
            var x=(float[])a.Next().Clone();var y=b.Next();for(int j=0;j<14;j++) Check(x[j]==y[j],"Seed reproducibility");
            if(last!=null) for(int j=0;j<9;j++) Check(Mathf.Abs(x[j]-last[j])*cfg.frameRate<=(j<2 ? 45 : j<6 ? 90 : 30)+.05f,"Generated speed bound");last=x;
        }
        Debug.Log("MOTION_PRIOR_VALIDATION_OK: frames, transforms, root guard, seed and speed bounds");
        EditorApplication.Exit(0);
    }
    public static void ValidatePlayback()
    {
        string path=Environment.GetEnvironmentVariable("COMMU_MOTION_PRIOR_COMPARISON");if(string.IsNullOrEmpty(path)) throw new ArgumentException("Missing comparison path");
        Build(true);var player=UnityEngine.Object.FindAnyObjectByType<MotionPriorComparison>();player.comparisonPath=path;player.Load();var report=player.MeasureAll();
        Check(report.recordedEndpointReplayMean<1e-4f,"Recorded pilot replay error");Debug.Log("MOTION_PRIOR_PLAYBACK_OK: "+JsonUtility.ToJson(report));EditorApplication.Exit(0);
    }
}
