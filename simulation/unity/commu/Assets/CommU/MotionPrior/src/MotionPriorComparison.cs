using System;
using System.IO;
using System.Collections.Generic;
using UnityEngine;

[Serializable] public class MotionPriorComparisonFrame
{
    public float timestamp;
    public float[] recordedAngles,predictedAngles,recordedState,predictedState;
}
[Serializable] public class MotionPriorComparisonBundle
{
    public int version;
    public float referenceLength;
    public string trajectory,mode,schemaHash,leftLabel,rightLabel;
    public MotionPriorMetadata rigMetadata;
    public MotionPriorComparisonFrame[] frames;
}
[Serializable] public class MotionPriorGeometryReport
{
    public string trajectory,mode,units="normalized by neutral base-to-head length",note="Unity applies joint limits for playback; raw violations counted before clamping.";
    public int frames,rawLimitViolationFrames;
    public float predictedEndpointVsAppliedGeometryMean,recordedEndpointReplayMean,torsoPositionConsistencyMean;
}

[DefaultExecutionOrder(500)]
public class MotionPriorComparison : MonoBehaviour
{
    public MotionPriorRig recorded,reconstructed;
    public string comparisonPath="";
    public bool playing;
    public float speed=1;
    public float Position { get; private set; }
    public int Frame { get; private set; }
    public string Status { get; private set; }="Choose exported comparison.json, then Load.";
    MotionPriorComparisonBundle bundle;
    bool ownsRecorded,ownsReconstructed;
    void Start() {if(!string.IsNullOrWhiteSpace(comparisonPath)) Load();}
    [ContextMenu("Load comparison")]
    public void Load()
    {
        Release();
        try
        {
            var next=JsonUtility.FromJson<MotionPriorComparisonBundle>(File.ReadAllText(MotionPriorCollector.Resolve(comparisonPath)));
            if(next==null || next.version!=1 || next.referenceLength<=0 || next.frames==null || next.frames.Length<2 || string.IsNullOrEmpty(next.schemaHash)) throw new InvalidDataException("Invalid comparison bundle");
            float previous=-1;
            foreach(var f in next.frames)
            {
                if(float.IsNaN(f.timestamp) || float.IsInfinity(f.timestamp) || f.timestamp<=previous || !Valid(f.recordedAngles,14) || !Valid(f.predictedAngles,14) || !Valid(f.recordedState,40) || !Valid(f.predictedState,40)) throw new InvalidDataException("Invalid comparison frame");
                previous=f.timestamp;
            }
            if(!recorded || !reconstructed) throw new InvalidOperationException("Both rigs are required");
            recorded.Setup();reconstructed.Setup();
            if(next.rigMetadata==null || next.rigMetadata.markers==null || next.rigMetadata.markers.Length!=5 || next.rigMetadata.joint_names==null || next.rigMetadata.joint_names.Length!=9 || next.rigMetadata.joint_limits_degrees==null || next.rigMetadata.joint_limits_degrees.Length!=9) throw new InvalidDataException("Missing rig metadata");
            foreach(var rig in new[] {recorded,reconstructed})
            {
                var points=rig.Markers;
                for(int i=0;i<5;i++)
                {
                    var m=next.rigMetadata.markers[i];
                    if(m.name!=MotionPriorRig.MarkerNames[i] || m.parent!=points[i].parent.name || !Valid(m.local_position,3) || !Valid(m.local_orientation_xyzw,4)) throw new InvalidDataException("Marker schema mismatch");
                    Vector3 p=new Vector3(m.local_position[0],m.local_position[1],m.local_position[2]);
                    Quaternion r=new Quaternion(m.local_orientation_xyzw[0],m.local_orientation_xyzw[1],m.local_orientation_xyzw[2],m.local_orientation_xyzw[3]);
                    if(Vector3.Distance(p,points[i].localPosition)>1e-5f || Quaternion.Angle(r,points[i].localRotation)>.01f) throw new InvalidDataException("Marker offset mismatch");
                }
            }
            for(int i=0;i<9;i++)
            {
                var l=CS_JointLimitDefinition.DefaultLimits[i];var expected=next.rigMetadata.joint_limits_degrees[i];
                if(next.rigMetadata.joint_names[i]!=MotionPriorRig.JointNames[i] || expected.min!=l.Min || expected.max!=l.Max) throw new InvalidDataException("Joint schema/limits mismatch");
            }
            ownsRecorded=recorded.controller.BeginExternalControl();if(!ownsRecorded) throw new InvalidOperationException("Recorded robot already controlled");
            ownsReconstructed=reconstructed.controller.BeginExternalControl();if(!ownsReconstructed) throw new InvalidOperationException("Reconstructed robot already controlled");
            recorded.controller.ApplyExternalPose(new float[14]);
            if(Mathf.Abs(Vector3.Distance(recorded.headPoint.position,recorded.basePoint.position)-next.referenceLength)>1e-3f) throw new InvalidDataException("Rig/reference length mismatch");
            bundle=next;Position=0;Frame=0;ApplyFrame(0);Status=next.mode+" | "+next.trajectory;
        }
        catch {bundle=null;Release();throw;}
    }
    static bool Valid(float[] v,int n) {if(v==null || v.Length!=n) return false;foreach(float x in v) if(float.IsNaN(x)||float.IsInfinity(x)) return false;return true;}
    public void ApplyFrame(int index)
    {
        if(bundle==null) return;Frame=Mathf.Clamp(index,0,bundle.frames.Length-1);
        var f=bundle.frames[Frame];recorded.controller.ApplyExternalPose(f.recordedAngles);reconstructed.controller.ApplyExternalPose(f.predictedAngles);
    }
    Vector3 ExpectedLocal(float[] state,int i) {int k=22+i*3;return MotionPriorRig.FromCanonical(new Vector3(state[k],state[k+1],state[k+2]))*bundle.referenceLength;}
    float Error(MotionPriorRig rig,float[] state)
    {
        float sum=0;for(int i=0;i<3;i++) sum+=Vector3.Distance(rig.LocalEndpoint(i),ExpectedLocal(state,i))/bundle.referenceLength;return sum/3;
    }
    public MotionPriorGeometryReport MeasureAll()
    {
        if(bundle==null) throw new InvalidOperationException("Load a comparison first");
        int old=Frame;var report=new MotionPriorGeometryReport {trajectory=bundle.trajectory,mode=bundle.mode,frames=bundle.frames.Length};
        for(int j=0;j<bundle.frames.Length;j++)
        {
            ApplyFrame(j);var f=bundle.frames[j];bool violation=false;
            for(int i=0;i<9;i++) {var l=CS_JointLimitDefinition.DefaultLimits[i];violation|=f.predictedAngles[i]<l.Min || f.predictedAngles[i]>l.Max;}
            if(violation) report.rawLimitViolationFrames++;
            report.predictedEndpointVsAppliedGeometryMean+=Error(reconstructed,f.predictedState);
            report.recordedEndpointReplayMean+=Error(recorded,f.recordedState);
            Vector3 p=MotionPriorRig.FromCanonical(new Vector3(f.predictedState[9],f.predictedState[10],f.predictedState[11]));
            report.torsoPositionConsistencyMean+=Vector3.Distance(p,reconstructed.TorsoPosition/bundle.referenceLength);
        }
        report.predictedEndpointVsAppliedGeometryMean/=report.frames;report.recordedEndpointReplayMean/=report.frames;report.torsoPositionConsistencyMean/=report.frames;ApplyFrame(old);
        string path=Path.Combine(Path.GetDirectoryName(MotionPriorCollector.Resolve(comparisonPath)),"unity_geometry_metrics.json");
        File.WriteAllText(path,JsonUtility.ToJson(report,true));Status="Geometry report saved: "+path;return report;
    }
    void Update()
    {
        if(!playing || bundle==null) return;
        Position=Mathf.Min(Position+Time.unscaledDeltaTime*Mathf.Max(0,speed),bundle.frames[bundle.frames.Length-1].timestamp);
        int i=Frame;while(i+1<bundle.frames.Length && bundle.frames[i+1].timestamp<=Position) i++;
        ApplyFrame(i);if(Position>=bundle.frames[bundle.frames.Length-1].timestamp) playing=false;
    }
    void Release()
    {
        if(ownsRecorded && recorded) recorded.controller.EndExternalControl();if(ownsReconstructed && reconstructed) reconstructed.controller.EndExternalControl();ownsRecorded=ownsReconstructed=false;
    }
    void OnDisable() {Release();}
    void OnDrawGizmos()
    {
        if(bundle==null || !reconstructed) return;var f=bundle.frames[Frame];
        for(int i=0;i<3;i++)
        {
            Vector3 expected=reconstructed.torsoPoint.position+reconstructed.torsoPoint.rotation*ExpectedLocal(f.predictedState,i);
            Gizmos.color=Color.magenta;Gizmos.DrawWireSphere(expected,.14f);Gizmos.DrawLine(expected,reconstructed.Endpoints[i].position);
        }
    }
    void OnGUI()
    {
        string left=bundle!=null&&!string.IsNullOrEmpty(bundle.leftLabel)?bundle.leftLabel:"Recorded";
        string right=bundle!=null&&!string.IsNullOrEmpty(bundle.rightLabel)?bundle.rightLabel:"Reconstructed";
        GUILayout.BeginArea(new Rect(15,15,800,235),GUI.skin.box);GUILayout.Label(left+" (left) / "+right+" (right) — "+Status);
        comparisonPath=GUILayout.TextField(comparisonPath);if(GUILayout.Button("Load comparison.json")) Load();
        if(bundle!=null)
        {
            if(GUILayout.Button(playing ? "Pause" : "Play")) playing=!playing;
            int chosen=Mathf.RoundToInt(GUILayout.HorizontalSlider(Frame,0,bundle.frames.Length-1));
            if(chosen!=Frame) {playing=false;Position=bundle.frames[chosen].timestamp;ApplyFrame(chosen);}
            GUILayout.Label("Frame "+Frame+" | predicted endpoint / applied-geometry error: "+Error(reconstructed,bundle.frames[Frame].predictedState).ToString("F5")+" reference lengths");
            if(GUILayout.Button("Measure all frames and save Unity geometry report")) MeasureAll();
        }
        GUILayout.EndArea();
    }
}
