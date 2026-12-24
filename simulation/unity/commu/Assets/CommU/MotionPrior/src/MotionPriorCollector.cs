using System;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

[Serializable] public class MotionPriorLimit { public string name; public float min,max; }
[Serializable] public class MotionPriorMarker { public string name,parent; public float[] local_position,local_orientation_xyzw; }
[Serializable] public class MotionPriorMetadata
{
    public int schema_version=1,seed,trajectory_id,frames;
    public bool complete;
    public string rig="CommU.prefab",source_axes="Unity right/up/forward",length_units="Unity model units, not calibrated metres",quaternion_order="xyzw",collision_validation="unavailable";
    public string[] joint_names=MotionPriorRig.JointNames,controller_mapping=MotionPriorRig.Mapping;
    public float fixed_timestep,reference_length;
    public float[] base_world_position,base_world_orientation_xyzw;
    public float[] unity_to_canonical={0,0,1,-1,0,0,0,1,0};
    public MotionPriorLimit[] joint_limits_degrees;
    public MotionPriorMarker[] markers;
    public MotionPriorCollectionConfig collection_config;
}

[DefaultExecutionOrder(500)]
public class MotionPriorCollector : MonoBehaviour
{
    public MotionPriorRig rig;
    public MotionPriorCollectionConfig config=new MotionPriorCollectionConfig();
    public string configurationPath="robot_motion_prior/configs/collection.json";
    [ContextMenu("Load collection.json configuration")] public void LoadConfiguration()
    {
        if(Running) throw new InvalidOperationException("Stop collection before changing configuration");
        var loaded=JsonUtility.FromJson<MotionPriorCollectionConfig>(File.ReadAllText(Resolve(configurationPath)));loaded.Validate();config=loaded;
    }
    public string outputDirectory="dataset/robot_motion_prior/raw";
    public bool Running { get; private set; }
    public string Status { get; private set; }="Review markers, then start pilot.";
    public int Recorded { get; private set; }
    StreamWriter writer;
    MotionPriorMetadata metadata;
    MotionPriorTrajectory trajectory;
    MotionPriorCollectionConfig activeConfig;
    string sessionDirectory,metadataPath;
    int totalFrames,trajectoryIndex,frame;
    double budget;
    Vector3 basePosition;Quaternion baseRotation;
    float referenceLength;
    public static string RepositoryRoot
    {
        get
        {
            var d=new DirectoryInfo(Application.dataPath);
            while(d!=null) {if(Directory.Exists(Path.Combine(d.FullName,"robot_motion_prior"))) return d.FullName;d=d.Parent;}
            throw new DirectoryNotFoundException("Cannot find repository root; use an absolute output directory.");
        }
    }
    public static string Resolve(string path) { return Path.IsPathRooted(path) ? path : Path.Combine(RepositoryRoot,path); }
    void Start() { config.Validate(); }
    [ContextMenu("Start pilot (5000 frames)")] public void StartPilot() { BeginSession(config.pilotFrames); }
    [ContextMenu("Start main (200000 frames)")] public void StartMain() { BeginSession(config.mainFrames); }
    [ContextMenu("Start additional random-reversal collection")]
    public void StartReversals()
    {
        if(Running) throw new InvalidOperationException("Stop collection first");
        config=JsonUtility.FromJson<MotionPriorCollectionConfig>(File.ReadAllText(Resolve("robot_motion_prior/configs/collection_reversals.json")));
        BeginSession(config.mainFrames);
    }
    public void BeginSession(int count,string absoluteOutput=null)
    {
        if(Running) throw new InvalidOperationException("Collection already running");
        config.Validate();activeConfig=JsonUtility.FromJson<MotionPriorCollectionConfig>(JsonUtility.ToJson(config));if(count<3 || count%config.framesPerTrajectory==1 || count%config.framesPerTrajectory==2) throw new ArgumentException("Last trajectory must have at least three frames");
        if(!rig) throw new InvalidOperationException("Missing rig");rig.Setup();
        if(!rig.controller.BeginExternalControl()) throw new InvalidOperationException("CommU already controlled");
        try
        {
            rig.controller.ApplyExternalPose(new float[14]);
            referenceLength=Vector3.Distance(rig.headPoint.position,rig.basePoint.position);
            if(referenceLength<=0) throw new InvalidOperationException("Invalid neutral reference length");
            sessionDirectory=Path.Combine(absoluteOutput ?? Resolve(outputDirectory),DateTime.UtcNow.ToString("yyyyMMddTHHmmssfffffffZ"));
            Directory.CreateDirectory(sessionDirectory);totalFrames=count;Recorded=0;trajectoryIndex=0;budget=0;
            Running=true;OpenTrajectory();Status="Recording: "+sessionDirectory;
        }
        catch { StopCollection();throw; }
    }
    void OpenTrajectory()
    {
        frame=0;int seed=unchecked(activeConfig.seed+trajectoryIndex*104729);
        trajectory=new MotionPriorTrajectory(activeConfig,seed);
        basePosition=rig.basePoint.position;baseRotation=rig.basePoint.rotation;
        metadata=new MotionPriorMetadata {seed=seed,trajectory_id=trajectoryIndex,fixed_timestep=1f/activeConfig.frameRate,
            reference_length=referenceLength,base_world_position=MotionPriorRig.Array(basePosition),base_world_orientation_xyzw=MotionPriorRig.Array(baseRotation),collection_config=activeConfig};
        metadata.joint_limits_degrees=new MotionPriorLimit[9];
        for(int i=0;i<9;i++) {var l=CS_JointLimitDefinition.DefaultLimits[i];metadata.joint_limits_degrees[i]=new MotionPriorLimit {name=MotionPriorRig.JointNames[i],min=l.Min,max=l.Max};}
        metadata.markers=new MotionPriorMarker[5];var points=rig.Markers;
        for(int i=0;i<5;i++) metadata.markers[i]=new MotionPriorMarker {name=MotionPriorRig.MarkerNames[i],parent=points[i].parent.name,local_position=MotionPriorRig.Array(points[i].localPosition),local_orientation_xyzw=MotionPriorRig.Array(points[i].localRotation)};
        string stem=Path.Combine(sessionDirectory,"trajectory_"+trajectoryIndex.ToString("D5"));metadataPath=stem+".json";
        SaveMetadata();writer=new StreamWriter(stem+".csv",false,new UTF8Encoding(false));
        var h=new StringBuilder("trajectory_id,frame,timestamp");
        Header(h,"q",9);Header(h,"torso_world_position",3);Header(h,"torso_world_orientation",4);Header(h,"torso_base_position",3);Header(h,"torso_base_orientation",4);
        foreach(string n in new[] {"left_hand","right_hand","head"}) {Header(h,n+"_world",3);Header(h,n+"_local",3);}
        writer.WriteLine(h);
    }
    static void Header(StringBuilder b,string name,int n) {for(int i=0;i<n;i++) b.Append(',').Append(name).Append('_').Append(i);}
    static void Values(StringBuilder b,float[] v) {foreach(float x in v) {if(float.IsNaN(x)||float.IsInfinity(x)) throw new InvalidDataException("Nonfinite sample");b.Append(',').Append(x.ToString("R",CultureInfo.InvariantCulture));}}
    void SaveMetadata() {string tmp=metadataPath+".tmp";File.WriteAllText(tmp,JsonUtility.ToJson(metadata,true));if(File.Exists(metadataPath)) File.Delete(metadataPath);File.Move(tmp,metadataPath);}
    public void StepSample()
    {
        if(!Running) return;
        try
        {
            rig.controller.ApplyExternalPose(trajectory.Next());
            if(Vector3.Distance(basePosition,rig.basePoint.position)>1e-5f || Quaternion.Angle(baseRotation,rig.basePoint.rotation)>1e-3f) throw new InvalidOperationException("Base frame moved during collection");
            var b=new StringBuilder();b.Append(trajectoryIndex).Append(',').Append(frame).Append(',').Append(((double)frame/activeConfig.frameRate).ToString("R",CultureInfo.InvariantCulture));
            var angles=new float[9];Array.Copy(rig.controller.JointAngles,angles,9);Values(b,angles);
            Values(b,MotionPriorRig.Array(rig.torsoPoint.position));Values(b,MotionPriorRig.Array(rig.torsoPoint.rotation));
            Values(b,MotionPriorRig.Array(rig.TorsoPosition));Values(b,MotionPriorRig.Array(rig.TorsoRotation));
            for(int i=0;i<3;i++) {Values(b,MotionPriorRig.Array(rig.Endpoints[i].position));Values(b,MotionPriorRig.Array(rig.LocalEndpoint(i)));}
            writer.WriteLine(b);frame++;Recorded++;
            if(frame>=activeConfig.framesPerTrajectory || Recorded>=totalFrames)
            {
                CloseTrajectory(true);
                if(Recorded>=totalFrames) {Running=false;rig.controller.EndExternalControl();Status="Complete: "+Recorded+" frames in "+sessionDirectory;Debug.Log(Status);}
                else {trajectoryIndex++;OpenTrajectory();}
            }
        }
        catch(Exception e) {Status="Stopped: "+e.Message;StopCollection();throw;}
    }
    void CloseTrajectory(bool complete)
    {
        if(writer==null) return;writer.Flush();writer.Dispose();writer=null;metadata.frames=frame;metadata.complete=complete;SaveMetadata();
    }
    [ContextMenu("Stop collection")] public void StopCollection()
    {
        CloseTrajectory(false);Running=false;
        if(rig && rig.controller && rig.controller.ExternalControl) rig.controller.EndExternalControl();
    }
    void Update()
    {
        if(!Running) return;
        if(activeConfig.stepsPerUpdate>1) {for(int i=0;i<activeConfig.stepsPerUpdate && Running;i++) StepSample();}
        else {budget+=Time.unscaledDeltaTime;while(budget>=1.0/activeConfig.frameRate && Running) {budget-=1.0/activeConfig.frameRate;StepSample();}}
    }
    void OnDisable() {StopCollection();}
    void OnGUI()
    {
        GUILayout.BeginArea(new Rect(15,15,620,175),GUI.skin.box);GUILayout.Label("CommU Motion Prior — "+Status);GUILayout.Label(Recorded+" frames | simulated "+(Running ? activeConfig.frameRate : config.frameRate)+" Hz | collision validation unavailable");
        if(!Running) {if(GUILayout.Button("Record 200,000 random-reversal extension frames")) StartReversals();if(GUILayout.Button("Start 5,000-frame pilot")) StartPilot();if(GUILayout.Button("Start 200,000-frame main collection (after pilot review)")) StartMain();}
        else if(GUILayout.Button("Stop (current trajectory remains incomplete)")) {StopCollection();Status="Stopped by user.";}
        GUILayout.EndArea();
    }
}
