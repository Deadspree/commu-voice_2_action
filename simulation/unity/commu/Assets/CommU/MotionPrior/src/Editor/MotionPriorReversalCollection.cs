using System;
using System.IO;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
public static class MotionPriorReversalCollection
{
    public static void Collect()
    {
        string output=Environment.GetEnvironmentVariable("COMMU_REVERSAL_OUTPUT");
        if(string.IsNullOrEmpty(output)) throw new ArgumentException("Set COMMU_REVERSAL_OUTPUT");
        var config=JsonUtility.FromJson<MotionPriorCollectionConfig>(File.ReadAllText(MotionPriorCollector.Resolve("robot_motion_prior/configs/collection_reversals.json")));
        // Verify generator determinism, limits, speed and acceleration before recording.
        for(int k=0;k<10;k++)
        {
            int seed=config.seed+k*104729;
            var a=new MotionPriorTrajectory(config,seed);var b=new MotionPriorTrajectory(config,seed);
            float[] prev=null,oldv=null;
            for(int f=0;f<6000;f++)
            {
                var x=(float[])a.Next().Clone();var y=b.Next();var v=new float[9];
                for(int j=0;j<9;j++)
                {
                    if(x[j]!=y[j]) throw new Exception("Non-deterministic");
                    if(prev!=null) {v[j]=(x[j]-prev[j])*30;float cap=j<2?45:j<6?90:30;if(Mathf.Abs(v[j])>cap+.02f) throw new Exception("Speed bound");}
                    if(oldv!=null && prev!=null && Mathf.Abs(v[j]-oldv[j])*30>(j<2?180:j<6?360:120)+.3f) throw new Exception("Acceleration bound");
                }
                if(prev!=null) oldv=v;prev=x;
            }
        }
        Debug.Log("REVERSAL_GENERATOR_OK");
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        var prefab=AssetDatabase.LoadAssetAtPath<GameObject>("Assets/CommU/CommU.prefab");
        var robot=(GameObject)PrefabUtility.InstantiatePrefab(prefab);
        var rig=robot.AddComponent<MotionPriorRig>();rig.Setup();
        var collector=new GameObject("Reversal collector").AddComponent<MotionPriorCollector>();collector.rig=rig;collector.config=config;
        collector.BeginSession(200000,output);
        while(collector.Running) collector.StepSample();
        if(collector.Recorded!=200000) throw new Exception("Wrong frame count");
        Debug.Log("REVERSAL_COLLECTION_OK frames=200000");
    }
}
