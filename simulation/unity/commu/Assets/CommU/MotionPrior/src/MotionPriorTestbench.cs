using System;
using System.IO;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

[Serializable] public class PriorProbeFrame { public float timestamp; public float[] angles,state,latent; }
[Serializable] public class PriorProbeClip { public int version; public PriorProbeFrame[] frames; }
[Serializable] public class PriorProbeInitial { public int id,startFrame; public string trajectory; public float[] state,angles; }
[Serializable] public class PriorProbeGoal { public int id,initialIndex; public string label; public int[] indices; public float[] angles; }
[Serializable] public class PriorProbeStats
{
    public int frames,rawLimitFrames,rawSpeedViolationTransitions,appliedSpeedViolationTransitions,invalidQuaternionFrames;
    public double seconds,maxOvershootDegrees,goalStartErrorDegrees,goalFinalErrorDegrees,goalBestErrorDegrees,goalHitSeconds,effectVsZeroMeanDegrees;
    public double[] referenceJointBinCoverage,appliedMaxSpeedDegrees,jointMinDegrees,jointMaxDegrees,selfVelocityConsistencyRms;
}
[Serializable] public class PriorProbeCase
{
    public string id,profile,file,terminationReason;
    public int initialIndex,goalIndex,requestedSteps,completedSteps;
    public PriorProbeStats stats;
}
[Serializable] public class PriorProbeJoint { public string name; public float min,max; public int[] counts; }
[Serializable] public class PriorProbeWorkspace { public string name; public float[] low,high; public int[] counts; }
[Serializable] public class PriorProbeReference { public PriorProbeJoint[] joints; public PriorProbeWorkspace[] workspaces; public float[] speedCaps; public int frames; public string split; }
[Serializable] public class PriorProbeSuite
{
    public int version,checkpointEpoch;
    public float beta,dt,referenceLength;
    public string checkpointSha256,dataIdentity;
    public MotionPriorMetadata rigMetadata;
    public PriorProbeInitial[] initials;
    public PriorProbeGoal[] goals;
    public PriorProbeCase[] cases;
    public PriorProbeReference reference;
}
[Serializable] public class PriorProbeUnityReport
{
    public string id;
    public int frames,rawLimitFrames,appliedSpeedViolationTransitions,validCoverageFrames;
    public double initialGeometryError,initialOrientationErrorDegrees,endpointGeometryMean,torsoGeometryMean,torsoOrientationMeanDegrees;
    public double torsoVelocityConsistencyRms,angularVelocityConsistencyRms,endpointVelocityConsistencyRms;
    public double goalFinalAppliedErrorDegrees,goalBestAppliedErrorDegrees,holdFraction;
    public double[] workspaceCoverage=new double[3];
    public int[] workspaceOutsideFrames=new int[3];
    public int[] workspaceVisitedCounts=new int[3];
    public int[] workspaceReferenceOccupied=new int[3];
}
[Serializable] public class PriorProbeUnitySuiteReport
{
    public string checkpointSha256, note="Raw full-state feedback. Unity clamps display only. Coverage uses valid raw-angle frames and actual rig FK; spatial units are reference lengths. Speed caps are collector settings. Collision testing is unavailable.";
    public PriorProbeUnityReport[] cases;
    public double[] aggregateGenerationWorkspaceCoverage;
}

// Offline generated probes: no dependency on Python or Torch inside Unity.
public class MotionPriorTestbench : MonoBehaviour
{
    public MotionPriorRig generatedA,referenceRig,generatedB;
    public Camera view;
    public string suitePath="outputs/robot_motion_prior/kl_ablation_20261120T031904Z/beta_0p01/testbench_v1/testbench.json";
    public bool playing,showTrails=true;
    public float speed=1;
    public int mode,initialIndex,goalIndex,profileA=2,profileB;
    public float Position { get; private set; }
    public string Status { get; private set; }="Press Play to load the beta=0.01 testbench.";
    public PriorProbeSuite Suite { get; private set; }
    static readonly string[] Profiles={"zero","constant","smooth","random","random2"};
    readonly Dictionary<string,PriorProbeClip> clips=new Dictionary<string,PriorProbeClip>();
    readonly Dictionary<string,Measured> measured=new Dictionary<string,Measured>();
    PriorProbeCase a,b;
    bool ownedA,ownedB,ownedReference,busy,showDetails;
    Rect detailsRect=new Rect(30,285,1000,330);
    LineRenderer[] lines;
    Material trailMaterial;
    string root;
    class Measured
    {
        public PriorProbeUnityReport report;
        public Vector3[][] trails;
        public bool[][] occupied;
    }
    void Start() {try {Load();} catch(Exception e) {Status=e.Message;Debug.LogException(e);}}
    static bool Valid(float[] v,int n) {if(v==null||v.Length!=n)return false;foreach(float x in v)if(float.IsNaN(x)||float.IsInfinity(x))return false;return true;}
    public void Load()
    {
        Release(); clips.Clear();measured.Clear();Suite=null;playing=false;
        try
        {
            string path=MotionPriorCollector.Resolve(suitePath);root=Path.GetDirectoryName(path);
            var s=JsonUtility.FromJson<PriorProbeSuite>(File.ReadAllText(path));
            if(s==null||s.version!=1||s.cases==null||s.cases.Length==0||s.initials==null||s.goals==null||s.reference==null||s.referenceLength<=0||s.dt<=0)throw new InvalidDataException("Invalid testbench suite");
            if(s.rigMetadata==null||s.rigMetadata.markers==null||s.rigMetadata.markers.Length!=5||s.rigMetadata.joint_limits_degrees==null||s.rigMetadata.joint_limits_degrees.Length!=9||s.rigMetadata.controller_mapping==null||s.rigMetadata.controller_mapping.Length!=9)throw new InvalidDataException("Missing rig metadata");
            if(!generatedA||!referenceRig||!generatedB)throw new InvalidOperationException("Three testbench rigs are required");
            foreach(var rig in new[]{generatedA,referenceRig,generatedB})
            {
                rig.Setup();
                for(int i=0;i<5;i++)
                {
                    var m=s.rigMetadata.markers[i];var point=rig.Markers[i];
                    if(m.name!=MotionPriorRig.MarkerNames[i]||m.parent!=point.parent.name||!Valid(m.local_position,3)||!Valid(m.local_orientation_xyzw,4))throw new InvalidDataException("Marker schema mismatch");
                    var pos=new Vector3(m.local_position[0],m.local_position[1],m.local_position[2]);
                    var rot=new Quaternion(m.local_orientation_xyzw[0],m.local_orientation_xyzw[1],m.local_orientation_xyzw[2],m.local_orientation_xyzw[3]);
                    if(Vector3.Distance(point.localPosition,pos)>1e-5f||Quaternion.Angle(point.localRotation,rot)>.01f)throw new InvalidDataException("Marker offset mismatch");
                }
            }
            for(int j=0;j<9;j++)
            {
                var l=CS_JointLimitDefinition.DefaultLimits[j];var expected=s.rigMetadata.joint_limits_degrees[j];
                if(expected.name!=MotionPriorRig.JointNames[j]||s.rigMetadata.controller_mapping[j]!=MotionPriorRig.Mapping[j]||expected.min!=l.Min||expected.max!=l.Max)throw new InvalidDataException("Joint mapping/limits mismatch");
            }
            ownedA=generatedA.controller.BeginExternalControl();ownedB=generatedB.controller.BeginExternalControl();ownedReference=referenceRig.controller.BeginExternalControl();
            if(!ownedA||!ownedB||!ownedReference)throw new InvalidOperationException("A testbench robot is already controlled");
            foreach(var rig in new[]{generatedA,referenceRig,generatedB})
            {
                rig.controller.ApplyExternalPose(new float[14]);
                if(Mathf.Abs(Vector3.Distance(rig.headPoint.position,rig.basePoint.position)-s.referenceLength)>1e-3f)throw new InvalidDataException("Reference length mismatch");
            }
            Suite=s;MakeTrails();Select();Status="Loaded beta="+s.beta+", epoch "+s.checkpointEpoch+" | "+s.cases.Length+" probes";
        }
        catch {Suite=null;Release();throw;}
    }
    PriorProbeClip Clip(PriorProbeCase c)
    {
        if(clips.TryGetValue(c.id,out var value))return value;
        if(Path.GetFileName(c.file)!=c.file)throw new InvalidDataException("Invalid clip path");
        value=JsonUtility.FromJson<PriorProbeClip>(File.ReadAllText(Path.Combine(root,c.file)));
        if(value==null||value.version!=1||value.frames==null||value.frames.Length!=c.completedSteps+1)throw new InvalidDataException("Invalid clip length");
        for(int i=0;i<value.frames.Length;i++)
        {
            var f=value.frames[i];
            if(!Valid(f.angles,14)||!Valid(f.state,40)||!Valid(f.latent,32)||float.IsNaN(f.timestamp)||float.IsInfinity(f.timestamp)||Mathf.Abs(f.timestamp-i*Suite.dt)>1e-3f)throw new InvalidDataException("Invalid probe frame");
        }
        clips[c.id]=value;return value;
    }
    PriorProbeCase Find(int initial,string profile,int goal)
    {
        foreach(var c in Suite.cases)if(c.initialIndex==initial&&c.profile==profile&&c.goalIndex==goal)return c;
        throw new InvalidDataException("Probe selection missing");
    }
    public void Select()
    {
        if(Suite==null)return;
        initialIndex=Mathf.Clamp(initialIndex,0,Suite.initials.Length-2);goalIndex=Mathf.Clamp(goalIndex,0,Suite.goals.Length-1);
        if(mode==1)
        {
            var g=Suite.goals[goalIndex];a=Find(g.initialIndex,"search",goalIndex);b=Find(g.initialIndex,profileB==0?"zero":"random",goalIndex);
            referenceRig.controller.ApplyExternalPose(g.angles);
        }
        else
        {
            a=Find(initialIndex,Profiles[profileA],-1);b=Find(initialIndex,Profiles[profileB],-1);
            referenceRig.controller.ApplyExternalPose(Suite.initials[initialIndex].angles);
        }
        Measure(a);Measure(b);Position=0;playing=false;ApplyTime(0);
    }
    static Vector3 V(float[] x,int k) {return new Vector3(x[k],x[k+1],x[k+2]);}
    static double Distance(Vector3 p,float[] x,int k)
    {
        double a=p.x-(double)x[k],b=p.y-(double)x[k+1],c=p.z-(double)x[k+2];return Math.Sqrt(a*a+b*b+c*c);
    }
    static int Bin(double v,double low,double high,int count) {return Math.Max(0,Math.Min(count-1,(int)Math.Floor((v-low)/Math.Max(1e-8,high-low)*count)));}
    public PriorProbeUnityReport Measure(PriorProbeCase c)
    {
        if(measured.TryGetValue(c.id,out var old))return old.report;
        var clip=Clip(c);int n=clip.frames.Length;
        var r=new PriorProbeUnityReport{id=c.id,frames=n,goalBestAppliedErrorDegrees=double.MaxValue};
        var m=new Measured{report=r,trails=new Vector3[3][],occupied=new bool[3][]};
        for(int k=0;k<3;k++){m.trails[k]=new Vector3[n];m.occupied[k]=new bool[216];}
        var torso=new Vector3[n];var quat=new Quaternion[n];var ends=new Vector3[n,3];
        float[] last=null;double previousGoal=0;int held=0;
        for(int i=0;i<n;i++)
        {
            var f=clip.frames[i];generatedA.controller.ApplyExternalPose(f.angles);
            var applied=generatedA.controller.JointAngles;bool valid=true,fast=false;
            for(int j=0;j<9;j++)
            {
                var l=CS_JointLimitDefinition.DefaultLimits[j];valid &= f.angles[j]>=l.Min-.0001f&&f.angles[j]<=l.Max+.0001f;
                if(last!=null)fast |= Math.Abs((double)applied[j]-last[j])/Suite.dt>Suite.reference.speedCaps[j]+.05;
            }
            last=(float[])applied.Clone();if(!valid)r.rawLimitFrames++;else r.validCoverageFrames++;
            if(fast)r.appliedSpeedViolationTransitions++;
            torso[i]=MotionPriorRig.Canonical(generatedA.TorsoPosition)/Suite.referenceLength;
            // C maps Unity vectors to canonical coordinates and has det(C)=-1.
            // C R C^T therefore maps quaternion xyz by det(C)*C, not a
            // quaternion basis conjugation (which cannot represent reflection).
            var unityQ=generatedA.TorsoRotation;
            quat[i]=new Quaternion(-unityQ.z,unityQ.x,-unityQ.y,unityQ.w);
            double te=Distance(torso[i],f.state,9);r.torsoGeometryMean+=te;
            double qnorm=0;for(int j=12;j<16;j++)qnorm+=(double)f.state[j]*f.state[j];qnorm=Math.Sqrt(qnorm);
            if(qnorm>=1e-6)
            {
                var raw=new Quaternion((float)(f.state[12]/qnorm),(float)(f.state[13]/qnorm),(float)(f.state[14]/qnorm),(float)(f.state[15]/qnorm));
                double angleError=Quaternion.Angle(quat[i],raw);
                r.torsoOrientationMeanDegrees+=angleError;if(i==0)r.initialOrientationErrorDegrees=angleError;
            }
            double ee=0;
            for(int k=0;k<3;k++)
            {
                var p=MotionPriorRig.Canonical(generatedA.LocalEndpoint(k))/Suite.referenceLength;ends[i,k]=p;
                ee+=Distance(p,f.state,22+k*3)/3;
                m.trails[k][i]=Quaternion.Inverse(generatedA.basePoint.rotation)*(generatedA.Endpoints[k].position-generatedA.basePoint.position);
                var w=Suite.reference.workspaces[k];bool inside=true;
                for(int j=0;j<3;j++)inside &= p[j]>=w.low[j]&&p[j]<=w.high[j];
                if(valid)
                {
                    if(!inside)r.workspaceOutsideFrames[k]++;
                    else {int cell=Bin(p.x,w.low[0],w.high[0],6)*36+Bin(p.y,w.low[1],w.high[1],6)*6+Bin(p.z,w.low[2],w.high[2],6);m.occupied[k][cell]=true;}
                }
            }
            r.endpointGeometryMean+=ee;if(i==0)r.initialGeometryError=Math.Max(te,ee);
            if(c.goalIndex>=0)
            {
                var g=Suite.goals[c.goalIndex];double error=0;
                foreach(int j in g.indices)error+=Math.Abs((double)applied[j]-g.angles[j])/g.indices.Length;
                previousGoal=error;r.goalBestAppliedErrorDegrees=Math.Min(r.goalBestAppliedErrorDegrees,error);
            }
            if(i>0)
            {
                bool still=true;for(int j=0;j<9;j++)still &= Math.Abs((double)f.angles[j]-clip.frames[i-1].angles[j])/Suite.dt<1;
                if(still)held++;
            }
        }
        double lin=0,ang=0,ep=0;
        for(int i=1;i+1<n;i++)
        {
            var f=clip.frames[i];var v=(torso[i+1]-torso[i-1])/(2*Suite.dt);double e=Distance(v,f.state,16);lin+=e*e;
            var delta=quat[i+1]*Quaternion.Inverse(quat[i-1]);delta.ToAngleAxis(out float angle,out Vector3 axis);if(angle>180)angle-=360;
            v=angle<1e-6f&&angle> -1e-6f?Vector3.zero:axis*(angle*Mathf.Deg2Rad/(2*Suite.dt));e=Distance(v,f.state,19);ang+=e*e;
            for(int k=0;k<3;k++){v=(ends[i+1,k]-ends[i-1,k])/(2*Suite.dt);e=Distance(v,f.state,31+3*k);ep+=e*e;}
        }
        r.torsoVelocityConsistencyRms=Math.Sqrt(lin/Math.Max(1,(n-2)*3));r.angularVelocityConsistencyRms=Math.Sqrt(ang/Math.Max(1,(n-2)*3));r.endpointVelocityConsistencyRms=Math.Sqrt(ep/Math.Max(1,(n-2)*9));
        r.endpointGeometryMean/=n;r.torsoGeometryMean/=n;r.torsoOrientationMeanDegrees/=n;
        r.holdFraction=held/(double)Math.Max(1,n-1);r.goalFinalAppliedErrorDegrees=previousGoal;if(c.goalIndex<0)r.goalBestAppliedErrorDegrees=0;
        for(int k=0;k<3;k++)
        {
            int hit=0,occupied=0,visited=0;var counts=Suite.reference.workspaces[k].counts;
            for(int j=0;j<216;j++){if(counts[j]>0){occupied++;if(m.occupied[k][j])hit++;}if(m.occupied[k][j])visited++;}
            r.workspaceReferenceOccupied[k]=occupied;r.workspaceVisitedCounts[k]=visited;r.workspaceCoverage[k]=hit/(double)Math.Max(1,occupied);
        }
        measured[c.id]=m;return r;
    }
    public PriorProbeUnitySuiteReport MeasureAll()
    {
        if(Suite==null)throw new InvalidOperationException("Load suite first");
        var reports=new List<PriorProbeUnityReport>();foreach(var c in Suite.cases)reports.Add(Measure(c));
        var result=new PriorProbeUnitySuiteReport{checkpointSha256=Suite.checkpointSha256,cases=reports.ToArray(),aggregateGenerationWorkspaceCoverage=new double[3]};
        for(int k=0;k<3;k++)
        {
            var occupied=new bool[216];foreach(var c in Suite.cases)if(c.goalIndex<0)for(int j=0;j<216;j++)occupied[j]|=measured[c.id].occupied[k][j];
            int refCount=0,hits=0;for(int j=0;j<216;j++)if(Suite.reference.workspaces[k].counts[j]>0){refCount++;if(occupied[j])hits++;}
            result.aggregateGenerationWorkspaceCoverage[k]=hits/(double)Math.Max(1,refCount);
        }
        File.WriteAllText(Path.Combine(root,"unity_suite_metrics.json"),JsonUtility.ToJson(result,true));ApplyTime(Position);Status="Saved unity_suite_metrics.json beside testbench.json";return result;
    }
    IEnumerator MeasureAsync()
    {
        busy=true;playing=false;
        try {int i=0;foreach(var c in Suite.cases){Measure(c);Status="Measuring "+(++i)+" / "+Suite.cases.Length;yield return null;}MeasureAll();}
        finally {busy=false;ApplyTime(Position);}
    }
    void MakeTrails()
    {
        if(lines!=null)return;
        var shader=Shader.Find("Sprites/Default");if(!shader)throw new InvalidOperationException("Trail shader unavailable");trailMaterial=new Material(shader);
        lines=new LineRenderer[6];var colors=new[]{Color.cyan,new Color(.65f,.2f,1),new Color(1,.65f,0)};
        for(int i=0;i<6;i++){var obj=new GameObject("Actual FK trail "+i);obj.transform.SetParent(transform);var l=obj.AddComponent<LineRenderer>();l.sharedMaterial=trailMaterial;l.widthMultiplier=.045f;l.startColor=l.endColor=colors[i%3];lines[i]=l;}
    }
    void Apply(PriorProbeCase c,MotionPriorRig rig,int offset,float time)
    {
        var clip=Clip(c);int f=Mathf.Clamp(Mathf.FloorToInt((time+1e-5f)/Suite.dt),0,clip.frames.Length-1);rig.controller.ApplyExternalPose(clip.frames[f].angles);
        var m=measured[c.id];
        for(int k=0;k<3;k++)
        {
            var l=lines[offset+k];l.enabled=showTrails;l.positionCount=f+1;
            for(int i=0;i<=f;i++)l.SetPosition(i,rig.basePoint.position+rig.basePoint.rotation*m.trails[k][i]);
        }
    }
    public void ApplyTime(float time) {if(Suite==null||a==null)return;Position=Mathf.Clamp(time,0,Duration());Apply(a,generatedA,0,Position);Apply(b,generatedB,3,Position);}
    float Duration() {return Mathf.Max(a.requestedSteps,b.requestedSteps)*Suite.dt;}
    void Update()
    {
        if(view){float h=Mathf.Clamp((Screen.height-270f)/Mathf.Max(1,Screen.height),.15f,1);view.rect=new Rect(0,0,1,h);view.orthographicSize=Mathf.Max(9,22/Mathf.Max(.1f,Screen.width/(Screen.height*h)));}
        if(playing&&!busy&&Suite!=null){ApplyTime(Position+Time.unscaledDeltaTime*speed);if(Position>=Duration())playing=false;}
    }
    void Release()
    {
        if(ownedA&&generatedA)generatedA.controller.EndExternalControl();if(ownedB&&generatedB)generatedB.controller.EndExternalControl();if(ownedReference&&referenceRig)referenceRig.controller.EndExternalControl();ownedA=ownedB=ownedReference=false;
    }
    void OnDisable() {playing=false;Release();}
    void OnDestroy(){if(trailMaterial)DestroyImmediate(trailMaterial);}
    string Stats(PriorProbeCase c)
    {
        var m=measured[c.id].report;var s=c.stats;
        string text=c.profile+" | "+c.completedSteps+"/"+c.requestedSteps+" steps | "+c.terminationReason+"\nRaw limit frames: "+s.rawLimitFrames+" / "+s.frames+" | applied speed violations: "+s.appliedSpeedViolationTransitions+"\n";
        if(mode==1)text+="Goal error start/final (raw): "+s.goalStartErrorDegrees.ToString("F2")+" / "+s.goalFinalErrorDegrees.ToString("F2")+" deg | hit: "+(s.goalHitSeconds<0?"no":s.goalHitSeconds.ToString("F2")+" s");
        else text+="FK workspace coverage L/R/H: "+m.workspaceCoverage[0].ToString("P0")+" / "+m.workspaceCoverage[1].ToString("P0")+" / "+m.workspaceCoverage[2].ToString("P0")+" | hold: "+m.holdFraction.ToString("P0");
        return text+"\nRaw endpoint / applied FK gap: "+m.endpointGeometryMean.ToString("G3")+" reference lengths (whole clip)";
    }
    void OnGUI()
    {
        GUILayout.BeginArea(new Rect(8,5,Screen.width-16,265),GUI.skin.box);
        GUILayout.Label("CommU prior testbench"+(Suite==null?"":" | beta="+Suite.beta+" | epoch "+Suite.checkpointEpoch)+" | "+Status);
        if(Suite==null){suitePath=GUILayout.TextField(suitePath);if(GUILayout.Button("Load testbench.json"))try{Load();}catch(Exception e){Status=e.Message;}GUILayout.EndArea();return;}
        GUI.enabled=!busy;
        int next=GUILayout.Toolbar(mode,new[]{"Motion coverage","Latent control / joint goals","Stability (20 s)"});if(next!=mode){mode=next;profileB=0;Select();}
        GUILayout.BeginHorizontal();
        if(GUILayout.Button("Previous",GUILayout.Width(85))){if(mode==1)goalIndex=(goalIndex+Suite.goals.Length-1)%Suite.goals.Length;else initialIndex=(initialIndex+Suite.initials.Length-2)%(Suite.initials.Length-1);Select();}
        GUILayout.Label(mode==1?Suite.goals[goalIndex].label:"Initial "+(initialIndex+1)+" / "+(Suite.initials.Length-1)+" | "+Suite.initials[initialIndex].trajectory+" frame "+Suite.initials[initialIndex].startFrame);
        if(GUILayout.Button("Next",GUILayout.Width(85))){if(mode==1)goalIndex=(goalIndex+1)%Suite.goals.Length;else initialIndex=(initialIndex+1)%(Suite.initials.Length-1);Select();}GUILayout.EndHorizontal();
        GUILayout.BeginHorizontal();GUILayout.Label("A",GUILayout.Width(18));
        if(mode!=1){next=GUILayout.Toolbar(profileA,Profiles);if(next!=profileA){profileA=next;Select();}}else GUILayout.Label("Search over latent sequences (64 candidates, 4-step horizon)");
        GUILayout.Label("B",GUILayout.Width(18));next=GUILayout.Toolbar(mode==1?(profileB==0?0:1):profileB,mode==1?new[]{"zero","random"}:Profiles);if(next!= (mode==1?(profileB==0?0:1):profileB)){profileB=mode==1?(next==0?0:3):next;Select();}GUILayout.EndHorizontal();
        GUILayout.BeginHorizontal();if(GUILayout.Button(playing?"Pause":"Play",GUILayout.Width(70)))playing=!playing;if(GUILayout.Button("Restart",GUILayout.Width(70))){playing=false;ApplyTime(0);}bool trails=GUILayout.Toggle(showTrails,"Actual FK trails");if(trails!=showTrails){showTrails=trails;ApplyTime(Position);}showDetails=GUILayout.Toggle(showDetails,"Joint / stability details");GUILayout.Label("View speed "+speed.ToString("F1")+"x",GUILayout.Width(110));speed=GUILayout.HorizontalSlider(speed,.1f,2,GUILayout.Width(100));if(GUILayout.Button("Measure all / save report"))StartCoroutine(MeasureAsync());GUILayout.EndHorizontal();
        float chosen=GUILayout.HorizontalSlider(Position,0,Duration());if(Mathf.Abs(chosen-Position)>1e-5f){playing=false;ApplyTime(chosen);}GUILayout.Label(Position.ToString("F2")+" / "+Duration().ToString("F2")+" s | Feedback is raw predicted state. Display applies limits. Early failures hold last pose; collision checks unavailable.");
        GUILayout.BeginHorizontal();GUILayout.Label("LEFT: Generated A\n"+Stats(a),GUILayout.Width((Screen.width-30)*.42f));GUILayout.Label("CENTRE: "+(mode==1?"Static goal":"Static starting pose")+"\nNo recorded future states\nTrails: left hand cyan,\nright hand purple, head gold",GUILayout.Width((Screen.width-30)*.16f));GUILayout.Label("RIGHT: Generated B\n"+Stats(b));GUILayout.EndHorizontal();
        GUI.enabled=true;GUILayout.EndArea();
        if(showDetails)detailsRect=GUI.Window(1942,detailsRect,Details,"Whole-clip joint coverage, latent effect and consistency (drag to move)");
    }
    void Details(int id)
    {
        var x=a.stats;var y=b.stats;
        GUILayout.Label("Reference bins: 20 per joint; only raw-angle-valid frames count. Marginal coverage does not prove whole-body skill coverage.");
        GUILayout.BeginHorizontal();GUILayout.Label("Joint",GUILayout.Width(155));GUILayout.Label("A range (deg)",GUILayout.Width(150));GUILayout.Label("B range (deg)",GUILayout.Width(150));GUILayout.Label("A/B coverage",GUILayout.Width(140));GUILayout.Label("A/B max applied speed | cap (deg/s)");GUILayout.EndHorizontal();
        for(int j=0;j<9;j++)
        {
            GUILayout.BeginHorizontal();GUILayout.Label(MotionPriorRig.JointNames[j],GUILayout.Width(155));GUILayout.Label(x.jointMinDegrees[j].ToString("F1")+" to "+x.jointMaxDegrees[j].ToString("F1"),GUILayout.Width(150));GUILayout.Label(y.jointMinDegrees[j].ToString("F1")+" to "+y.jointMaxDegrees[j].ToString("F1"),GUILayout.Width(150));GUILayout.Label(x.referenceJointBinCoverage[j].ToString("P0")+" / "+y.referenceJointBinCoverage[j].ToString("P0"),GUILayout.Width(140));GUILayout.Label(x.appliedMaxSpeedDegrees[j].ToString("F1")+" / "+y.appliedMaxSpeedDegrees[j].ToString("F1")+" | "+Suite.reference.speedCaps[j]);GUILayout.EndHorizontal();
        }
        GUILayout.Label("Mean raw joint difference from matching zero-code run: A "+x.effectVsZeroMeanDegrees.ToString("F3")+" deg, B "+y.effectVsZeroMeanDegrees.ToString("F3")+" deg. Code influence alone does not prove goal control.");
        var r=measured[a.id].report;
        GUILayout.Label("A predicted velocity / applied FK derivative RMS: torso "+r.torsoVelocityConsistencyRms.ToString("G3")+", endpoints "+r.endpointVelocityConsistencyRms.ToString("G3")+" length/s; rotation "+r.angularVelocityConsistencyRms.ToString("G3")+" rad/s.");
        GUILayout.Label("A torso orientation / applied FK mean gap: "+r.torsoOrientationMeanDegrees.ToString("F2")+" deg. All metrics use full clip, not the current time.");
        GUI.DragWindow(new Rect(0,0,10000,20));
    }
}
