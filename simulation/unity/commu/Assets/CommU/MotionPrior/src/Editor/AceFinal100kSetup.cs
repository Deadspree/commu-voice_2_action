using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
public static class AceFinal100kSetup
{
 const string Scene="Assets/Scenes/AceFinal100kComparison.unity";
 const string Folder="outputs/ace_retargeting/velocity100k_20261124T071902Z/unity_last100k_v1/";
 static AceHumanComparison Build()
 {
  var p=AceHumanComparisonSetup.Build(Scene);
  p.gameObject.name="Human vs two final GANs";p.bestRig.name="Final GAN prior 20-20-140";p.lastRig.name="Final GAN prior 30-20-140";
  p.originalHumanSuitePath=Folder+"original/comparison_suite.json";p.halfHumanSuitePath=Folder+"half/comparison_suite.json";p.quarterHumanSuitePath=Folder+"quarter/comparison_suite.json";p.suitePath=p.halfHumanSuitePath;p.humanSpeedMode=1;EnsureViews(p);
  EditorSceneManager.SaveScene(p.gameObject.scene,Scene);AssetDatabase.SaveAssets();return p;
 }
 [MenuItem("CommU/ACE/Open human vs two final GANs (100k velocity)")]
 public static void Open(){if(!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())return;if(File.Exists(Scene))EditorSceneManager.OpenScene(Scene);else Build();var p=UnityEngine.Object.FindAnyObjectByType<AceHumanComparison>();EnsureViews(p);EditorSceneManager.SaveScene(p.gameObject.scene,Scene);}
 public static void EnsureViews(AceHumanComparison p)
 {
  var views=p.GetComponent<AceComparisonViews>();if(!views)views=p.gameObject.AddComponent<AceComparisonViews>();views.comparison=p;
  var overlay=p.GetComponent<AceKeypointOverlay>();if(!overlay)overlay=p.gameObject.AddComponent<AceKeypointOverlay>();overlay.views=views;
 }
 public static void Validate()
 {
  var p=Build();string root=Environment.GetEnvironmentVariable("COMMU_FINAL_100K_ROOT");if(string.IsNullOrEmpty(root))throw new Exception("Missing root");
  p.originalHumanSuitePath=Path.Combine(root,"original/comparison_suite.json");p.halfHumanSuitePath=Path.Combine(root,"half/comparison_suite.json");p.quarterHumanSuitePath=Path.Combine(root,"quarter/comparison_suite.json");
  for(int mode=0;mode<3;mode++)
  {
   p.SelectHumanSpeed(mode);p.MeasureAll();
   if(p.Suite.bestUpdate!=100000||p.Suite.lastUpdate!=100000)throw new Exception("Wrong checkpoint iteration");
   for(int i=0;i<3;i++){p.SelectClip(i);if(p.Metrics.best.initialReplayError>1e-4||p.Metrics.last.initialReplayError>1e-4||double.IsNaN(p.Metrics.best.appliedFeatureNorm)||double.IsNaN(p.Metrics.last.appliedFeatureNorm)||double.IsInfinity(p.Metrics.best.appliedFeatureNorm)||double.IsInfinity(p.Metrics.last.appliedFeatureNorm))throw new Exception("Invalid geometry");p.ApplyTime(4);Debug.Log("FINAL_100K_CLIP_OK mode="+mode+" clip="+i);}
  }
  p.SelectHumanSpeed(1);p.SelectClip(2);p.ApplyTime(4);
  var rt=new RenderTexture(1500,800,24);p.view.targetTexture=rt;p.view.Render();RenderTexture.active=rt;var tex=new Texture2D(1500,800,TextureFormat.RGB24,false);tex.ReadPixels(new Rect(0,0,1500,800),0,0);tex.Apply();File.WriteAllBytes("/private/tmp/commu_last100k/preview.png",tex.EncodeToPNG());p.view.targetTexture=null;RenderTexture.active=null;
  Debug.Log("FINAL_100K_VALIDATION_OK clips=9");EditorApplication.Exit(0);
 }
}
