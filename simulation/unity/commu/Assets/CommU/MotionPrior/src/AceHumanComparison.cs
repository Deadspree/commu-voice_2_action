using System;
using System.IO;
using System.Text;
using System.Globalization;
using System.Collections.Generic;
using UnityEngine;

[Serializable] public class AceMatchedFrame {public float timestamp;public float[] human,bestState,lastState,bestAngles,lastAngles,target;}
[Serializable] public class AceMatchedClip {public int version;public AceMatchedFrame[] frames;}
[Serializable] public class AceClipDescription {public string file,label,trajectory,terminationReason;public int startFrame,frames,targetHand;public float sourceStartSeconds,sourceEndSeconds,switchTime,activeSwitchSeconds,turnDegrees,oraclePositionError,ganResponseDelay,searchResponseDelay,jointResponseDelay;public float[] initialRobotState,accelerationCapsDegrees;public bool hasAccelerationCheck,searchFeasible,hasResponseMetric;}
[Serializable] public class AceMatchedSuite
{
    public int version,bestUpdate,lastUpdate;public float dt,referenceLength,humanSpeed;
    public string bestSha,lastSha,priorSha,humanManifestSha;public int[] humanParents;public float[] initialRobotState;
    public string title,middleLabel,rightLabel,goalDescription;
    public MotionPriorMetadata rigMetadata;public AceClipDescription[] clips;
}
[Serializable] public class AceGeometryMetrics
{
    public string model;public int update,frames,rawLimitFrames;
    public double rawFeatureNorm,appliedFeatureNorm,initialReplayError,maxRawOvershootDegrees,torsoOrientationErrorDegrees,torsoPositionError,torsoLinearVelocityError,torsoAngularVelocityError;
    public double[] endpointErrors=new double[3];
    public int postRawLimitFrames,postSpeedViolationTransitions,postSamples;
    public double targetTrackingError,targetVelocityError,maxPostSpeedExcessDegrees;
    public int postAccelerationViolationTransitions;public double maxPostAccelerationDegrees;
}
[Serializable] public class AceMatchedMetrics
{
    public string trajectory,terminationReason,bestSha,lastSha;
    public string note="Features use normalized physical coordinates; actual geometry follows clamped Unity angles. Raw feedback is never clamped. No collision/dynamics validation.";
    public float sourceStartSeconds,sourceEndSeconds;public AceGeometryMetrics best,last;
    public string middleLabel,rightLabel;
}

[DefaultExecutionOrder(500)]
public class AceHumanComparison : MonoBehaviour
{
    public MotionPriorRig bestRig,lastRig;
    public Camera view;
    public Vector3 humanAnchor=new Vector3(-14,9,0);
    public float humanDrawingScale=6;
    public string suitePath="outputs/ace_retargeting/gan_20261123T061338Z/human_comparison_v1/comparison_suite.json";
    public string speedOnlySuitePath="",accelerationSuitePath="";public int constraintMode=1;
    public string originalHumanSuitePath="",halfHumanSuitePath="",quarterHumanSuitePath="";public int humanSpeedMode=1;
    public float viewAngle;
    public bool playing;public float speed=1;public int clipIndex=1;
    public float Position {get;private set;}
    public int Frame {get;private set;}
    public string Status {get;private set;}="Enter Play to load matched BEAT2 / GAN comparisons.";
    public AceMatchedSuite Suite {get;private set;}
    public AceMatchedMetrics Metrics {get;private set;}
    AceMatchedClip clip;string directory;bool ownsBest,ownsLast;Material boneMaterial;
    Transform[] joints;LineRenderer[] bones;
    LineRenderer[] targetRings,targetLinks;Material targetMaterial;
    readonly Dictionary<int,AceMatchedClip> cache=new Dictionary<int,AceMatchedClip>();
    readonly Dictionary<int,AceMatchedMetrics> reports=new Dictionary<int,AceMatchedMetrics>();
    static readonly CultureInfo CI=CultureInfo.InvariantCulture;
    void Start(){try{Load();}catch(Exception e){Status=e.Message;Debug.LogException(e);}}
    static bool Finite(float x){return !float.IsNaN(x)&&!float.IsInfinity(x);}
    static bool Valid(float[] x,int length){if(x==null||x.Length!=length)return false;foreach(float v in x)if(!Finite(v))return false;return true;}
    public void Load()
    {
        Release();Suite=null;clip=null;Metrics=null;cache.Clear();reports.Clear();playing=false;
        try
        {
            string path=MotionPriorCollector.Resolve(suitePath);directory=Path.GetDirectoryName(path);
            var s=JsonUtility.FromJson<AceMatchedSuite>(File.ReadAllText(path));
            if(s==null||s.version!=1||s.clips==null||s.clips.Length==0||s.humanParents==null||s.humanParents.Length!=22||!Valid(s.initialRobotState,40)||s.referenceLength<=0||!Finite(s.referenceLength)||Mathf.Abs(s.dt-1f/30)>1e-6f)throw new InvalidDataException("Invalid matched suite");
            for(int j=1;j<22;j++)if(s.humanParents[j]<0||s.humanParents[j]>=j)throw new InvalidDataException("Invalid skeleton parents");
            if(!bestRig||!lastRig)throw new InvalidOperationException("Both robot rigs are required");
            var meta=s.rigMetadata;
            if(meta==null||meta.markers==null||meta.markers.Length!=5||meta.joint_limits_degrees==null||meta.joint_limits_degrees.Length!=9||meta.controller_mapping==null||meta.controller_mapping.Length!=9)throw new InvalidDataException("Rig metadata missing");
            foreach(var rig in new[]{bestRig,lastRig})
            {
                rig.Setup();
                for(int j=0;j<5;j++)
                {
                    var m=meta.markers[j];var point=rig.Markers[j];
                    if(m.name!=MotionPriorRig.MarkerNames[j]||m.parent!=point.parent.name||!Valid(m.local_position,3)||!Valid(m.local_orientation_xyzw,4))throw new InvalidDataException("Marker schema mismatch");
                    if(Vector3.Distance(point.localPosition,V(m.local_position,0))>1e-5f||Quaternion.Angle(point.localRotation,new Quaternion(m.local_orientation_xyzw[0],m.local_orientation_xyzw[1],m.local_orientation_xyzw[2],m.local_orientation_xyzw[3]))>.01f)throw new InvalidDataException("Marker transform mismatch");
                }
            }
            for(int j=0;j<9;j++){var l=CS_JointLimitDefinition.DefaultLimits[j];var m=meta.joint_limits_degrees[j];if(m.name!=MotionPriorRig.JointNames[j]||meta.controller_mapping[j]!=MotionPriorRig.Mapping[j]||m.min!=l.Min||m.max!=l.Max)throw new InvalidDataException("Joint schema mismatch");}
            ownsBest=bestRig.controller.BeginExternalControl();ownsLast=lastRig.controller.BeginExternalControl();if(!ownsBest||!ownsLast)throw new InvalidOperationException("Robot already controlled");
            foreach(var rig in new[]{bestRig,lastRig}){rig.controller.ApplyExternalPose(new float[14]);if(Mathf.Abs(Vector3.Distance(rig.headPoint.position,rig.basePoint.position)-s.referenceLength)>1e-3f)throw new InvalidDataException("Reference length mismatch");}
            Suite=s;MakeSkeleton();MakeTargets();SelectClip(clipIndex);
        }
        catch{Suite=null;clip=null;Release();throw;}
    }
    AceMatchedClip ReadClip(int index)
    {
        if(cache.TryGetValue(index,out var c))return c;
        var d=Suite.clips[index];if(Path.GetFileName(d.file)!=d.file)throw new InvalidDataException("Invalid clip path");
        c=JsonUtility.FromJson<AceMatchedClip>(File.ReadAllText(Path.Combine(directory,d.file)));
        if(c==null||c.version!=1||c.frames==null||c.frames.Length<2||c.frames.Length!=d.frames)throw new InvalidDataException("Invalid clip length");
        for(int i=0;i<c.frames.Length;i++)
        {
            var f=c.frames[i];if(!Valid(f.human,97)||!Valid(f.bestState,40)||!Valid(f.lastState,40)||!Valid(f.bestAngles,14)||!Valid(f.lastAngles,14)||!Finite(f.timestamp)||Math.Abs(f.timestamp-i*Suite.dt)>1e-4)throw new InvalidDataException("Invalid matched frame");
            var initial=d.initialRobotState??Suite.initialRobotState;if(!Valid(initial,40))throw new InvalidDataException("Invalid initial state");
            if(i==0)for(int j=0;j<40;j++)if(Math.Abs(f.bestState[j]-initial[j])>1e-6||Math.Abs(f.lastState[j]-initial[j])>1e-6)throw new InvalidDataException("Initial robot states differ");
            if(f.target!=null&&(!Valid(f.target,3)||d.targetHand<0||d.targetHand>2))throw new InvalidDataException("Invalid hand target");
            if(f.target!=null&&d.hasAccelerationCheck&&!Valid(d.accelerationCapsDegrees,9))throw new InvalidDataException("Missing acceleration envelope");
            if(f.target!=null&&i<Mathf.RoundToInt(d.switchTime/Suite.dt))for(int j=0;j<40;j++)if(Math.Abs(f.bestState[j]-f.lastState[j])>1e-5)throw new InvalidDataException("Search changed the shared pre-switch prefix");
            for(int j=0;j<3;j++)if(Math.Abs(f.human[27+j]-f.human[66+j])>1e-5)throw new InvalidDataException("Spine3 and human joint frame mismatch");
            var rotation=new Quaternion(f.human[69],f.human[70],f.human[71],f.human[72]);var indices=new[]{20,21,15};
            for(int k=0;k<3;k++)if(Vector3.Distance(V(f.human,66)+rotation*V(f.human,79+3*k),V(f.human,3*indices[k]))>1e-4f)throw new InvalidDataException("Human skeleton/end-effector frame mismatch");
        }
        cache[index]=c;return c;
    }
    public void SelectClip(int index)
    {
        if(Suite==null)return;clipIndex=Mathf.Clamp(index,0,Suite.clips.Length-1);clip=ReadClip(clipIndex);playing=false;Position=0;Frame=0;
        if(!reports.TryGetValue(clipIndex,out var r))r=MeasureSelected();Metrics=r;ApplyTime(0);
        Status=Suite.clips[clipIndex].label+" | "+Suite.clips[clipIndex].trajectory+" | "+Suite.clips[clipIndex].terminationReason;
    }
    public void SelectConstraintMode(int mode)
    {
        constraintMode=Mathf.Clamp(mode,0,1);suitePath=constraintMode==0?speedOnlySuitePath:accelerationSuitePath;Load();
    }
    public void SelectHumanSpeed(int mode)
    {
        humanSpeedMode=Mathf.Clamp(mode,0,2);suitePath=humanSpeedMode==0?originalHumanSuitePath:humanSpeedMode==1?halfHumanSuitePath:quarterHumanSuitePath;Load();
    }
    void MakeSkeleton()
    {
        if(joints!=null)return;
        var shader=Shader.Find("Sprites/Default");if(!shader)throw new InvalidOperationException("Skeleton shader missing");boneMaterial=new Material(shader);boneMaterial.color=new Color(.15f,.22f,.3f);
        joints=new Transform[22];bones=new LineRenderer[22];
        for(int j=0;j<22;j++)
        {
            var go=GameObject.CreatePrimitive(PrimitiveType.Sphere);go.name="BEAT2 joint "+j;go.transform.SetParent(transform);go.transform.localScale=Vector3.one*(j==15 ? .7f : (j==0||j==9 ? .24f : .16f));
            var col=go.GetComponent<Collider>();if(col)DestroyImmediate(col);
            go.GetComponent<Renderer>().sharedMaterial=boneMaterial;joints[j]=go.transform;
            if(j>0){var obj=new GameObject("BEAT2 bone "+j);obj.transform.SetParent(transform);var line=obj.AddComponent<LineRenderer>();line.sharedMaterial=boneMaterial;line.widthMultiplier=.1f;line.positionCount=2;line.startColor=line.endColor=new Color(.15f,.22f,.3f);bones[j]=line;}
        }
    }
    static Vector3 V(float[] x,int k){return new Vector3(x[k],x[k+1],x[k+2]);}
    void MakeTargets()
    {
        if(targetRings!=null)return;targetMaterial=new Material(Shader.Find("Sprites/Default"));targetRings=new LineRenderer[3];targetLinks=new LineRenderer[2];
        for(int j=0;j<3;j++)for(int k=0;k<(j==2?1:2);k++)
        {
            var o=new GameObject(k==0?"Selected-hand target ring":"Actual hand to target");o.transform.SetParent(transform);var line=o.AddComponent<LineRenderer>();line.sharedMaterial=targetMaterial;line.startColor=line.endColor=j==2?Color.yellow:Color.green;line.widthMultiplier=k==0?.06f:.025f;
            if(k==0){targetRings[j]=line;line.positionCount=25;}else{targetLinks[j]=line;line.positionCount=2;}
        }
    }
    public bool TryGetHumanJointPosition(int index,out Vector3 position)
    {
        position=Vector3.zero;if(joints==null||index<0||index>=joints.Length||!joints[index])return false;
        position=joints[index].position;return true;
    }
    public void ApplyTime(float time)
    {
        if(clip==null)return;Position=Mathf.Clamp(time,0,clip.frames[clip.frames.Length-1].timestamp);Frame=Mathf.Clamp(Mathf.FloorToInt((Position+1e-5f)/Suite.dt),0,clip.frames.Length-1);
        var f=clip.frames[Frame];bestRig.controller.ApplyExternalPose(f.bestAngles);lastRig.controller.ApplyExternalPose(f.lastAngles);
        var facing=Quaternion.Euler(0,180,0);
        for(int j=0;j<22;j++)joints[j].position=humanAnchor+facing*MotionPriorRig.FromCanonical(V(f.human,3*j))*humanDrawingScale;
        for(int j=1;j<22;j++){bones[j].SetPosition(0,joints[Suite.humanParents[j]].position);bones[j].SetPosition(1,joints[j].position);}
        for(int j=0;j<2;j++)
        {
            bool active=f.target!=null;targetRings[j].enabled=targetLinks[j].enabled=active;if(!active)continue;
            var rig=j==0?bestRig:lastRig;var center=rig.torsoPoint.position+rig.torsoPoint.rotation*MotionPriorRig.FromCanonical(V(f.target,0))*Suite.referenceLength;
            for(int k=0;k<=24;k++){float a=k*Mathf.PI*2/24;targetRings[j].SetPosition(k,center+rig.torsoPoint.rotation*new Vector3(Mathf.Cos(a)*.25f,Mathf.Sin(a)*.25f,0));}
            targetLinks[j].SetPosition(0,rig.Endpoints[Suite.clips[clipIndex].targetHand].position);targetLinks[j].SetPosition(1,center);
        }
        targetRings[2].enabled=f.target!=null;if(f.target!=null){var center=joints[Suite.clips[clipIndex].targetHand==0?20:21].position;for(int k=0;k<=24;k++){float a=k*Mathf.PI*2/24;targetRings[2].SetPosition(k,center+new Vector3(Mathf.Cos(a)*.2f,Mathf.Sin(a)*.2f,0));}}
    }
    float[] Geometry(MotionPriorRig rig,float[] angles)
    {
        rig.controller.ApplyExternalPose(angles);var state=new float[40];for(int j=0;j<9;j++)state[j]=rig.controller.JointAngles[j]*Mathf.Deg2Rad;
        Copy(state,9,MotionPriorRig.Canonical(rig.TorsoPosition)/Suite.referenceLength);var q=rig.TorsoRotation;
        state[12]=-q.z;state[13]=q.x;state[14]=-q.y;state[15]=q.w; // reflection C R C^T
        for(int k=0;k<3;k++)Copy(state,22+k*3,MotionPriorRig.Canonical(rig.LocalEndpoint(k))/Suite.referenceLength);
        return state;
    }
    static void Copy(float[] x,int k,Vector3 v){x[k]=v.x;x[k+1]=v.y;x[k+2]=v.z;}
    static Quaternion Q(float[] x){return new Quaternion(x[12],x[13],x[14],x[15]);}
    void Derivatives(float[][] x)
    {
        for(int i=0;i<x.Length;i++)
        {
            int a=Math.Max(0,i-1),b=Math.Min(x.Length-1,i+1);float dt=(b-a)*Suite.dt;
            for(int j=0;j<3;j++)x[i][16+j]=(x[b][9+j]-x[a][9+j])/dt;
            var delta=Q(x[b])*Quaternion.Inverse(Q(x[a]));delta.ToAngleAxis(out float angle,out Vector3 axis);if(angle>180)angle-=360;
            Copy(x[i],19,Mathf.Abs(angle)<1e-5f?Vector3.zero:axis*(angle*Mathf.Deg2Rad/dt));
            for(int j=0;j<9;j++)x[i][31+j]=(x[b][22+j]-x[a][22+j])/dt;
        }
    }
    static double Distance(float[] a,int ai,float[] b,int bi,int count)
    {double sum=0;for(int j=0;j<count;j++){double d=(double)a[ai+j]-b[bi+j];sum+=d*d;}return Math.Sqrt(sum);}
    static double Feature(float[] human,float[] robot)
    {
        double dot=0;for(int j=0;j<4;j++)dot+=(double)human[69+j]*robot[12+j];double sign=dot<0?-1:1,sum=0;
        for(int j=0;j<22;j++){double d=(double)robot[9+j]-human[66+j]*(j>=3&&j<7?sign:1);sum+=d*d;}return Math.Sqrt(sum);
    }
    AceGeometryMetrics MeasureModel(MotionPriorRig rig,bool isBest,List<string> csv)
    {
        var frames=clip.frames;int n=frames.Length;var actual=new float[n][];
        var r=new AceGeometryMetrics{model=isBest?(Suite.middleLabel??"best"):(Suite.rightLabel??"last"),update=isBest?Suite.bestUpdate:Suite.lastUpdate,frames=n};
        var description=Suite.clips[clipIndex];int switchFrame=Mathf.RoundToInt(description.switchTime/Suite.dt);
        for(int i=0;i<n;i++)actual[i]=Geometry(rig,isBest?frames[i].bestAngles:frames[i].lastAngles);
        Derivatives(actual);
        for(int i=0;i<n;i++)
        {
            var f=frames[i];var raw=isBest?f.bestState:f.lastState;var angles=isBest?f.bestAngles:f.lastAngles;var h=f.human;bool invalid=false;
            for(int j=0;j<9;j++){var l=CS_JointLimitDefinition.DefaultLimits[j];double e=Math.Max(l.Min-(double)angles[j],(double)angles[j]-l.Max);if(e>1e-4)invalid=true;r.maxRawOvershootDegrees=Math.Max(r.maxRawOvershootDegrees,e);}
            if(invalid)r.rawLimitFrames++;
            if(f.target!=null)
            {
                if(i>=switchFrame-1&&invalid)r.postRawLimitFrames++;
                if(i>=Math.Max(1,switchFrame))
                {
                    r.postSamples++;int k=22+description.targetHand*3;r.targetTrackingError+=Distance(f.target,0,actual[i],k,3);
                    Vector3 av=(V(actual[i],k)-V(actual[i-1],k))/Suite.dt;Vector3 tv=(V(f.target,0)-V(frames[i-1].target,0))/Suite.dt;r.targetVelocityError+=Vector3.Distance(av,tv);
                    var previous=isBest?frames[i-1].bestAngles:frames[i-1].lastAngles;bool tooFast=false;var cfg=Suite.rigMetadata.collection_config;
                    for(int j=0;j<9;j++){double cap=j<2?cfg.torsoSpeedDegrees:j<6?cfg.armSpeedDegrees:cfg.headSpeedDegrees;double excess=Math.Abs((double)angles[j]-previous[j])/Suite.dt-cap;r.maxPostSpeedExcessDegrees=Math.Max(r.maxPostSpeedExcessDegrees,excess);tooFast|=excess>.05;}
                    if(tooFast)r.postSpeedViolationTransitions++;
                    if(i>=2)
                    {
                        var before=isBest?frames[i-2].bestAngles:frames[i-2].lastAngles;bool tooAbrupt=false;
                        for(int j=0;j<9;j++){double acceleration=Math.Abs(((double)angles[j]-2*previous[j]+before[j])/(Suite.dt*Suite.dt));r.maxPostAccelerationDegrees=Math.Max(r.maxPostAccelerationDegrees,acceleration);if(description.hasAccelerationCheck)tooAbrupt|=acceleration>description.accelerationCapsDegrees[j]+1.0;}
                        if(tooAbrupt)r.postAccelerationViolationTransitions++;
                    }
                }
            }
            if(i==0){r.initialReplayError=Math.Max(Distance(actual[i],9,raw,9,3),Distance(actual[i],22,raw,22,9));}
            double applied=Feature(h,actual[i]),predicted=Feature(h,raw);
            // Exclude derivative edge stencils and the deliberately shared seed from means.
            if(i>0&&i+1<n){r.rawFeatureNorm+=predicted;r.appliedFeatureNorm+=applied;r.torsoPositionError+=Distance(h,66,actual[i],9,3);r.torsoLinearVelocityError+=Distance(h,73,actual[i],16,3);r.torsoAngularVelocityError+=Distance(h,76,actual[i],19,3);for(int k=0;k<3;k++)r.endpointErrors[k]+=Distance(h,79+3*k,actual[i],22+3*k,3);var target=new Quaternion(h[69],h[70],h[71],h[72]);r.torsoOrientationErrorDegrees+=Quaternion.Angle(target,Q(actual[i]));}
            double taskError=f.target==null?0:Distance(f.target,0,actual[i],22+description.targetHand*3,3);
            csv.Add(string.Join(",",new[]{r.model,i.ToString(CI),f.timestamp.ToString("R",CI),predicted.ToString("R",CI),applied.ToString("R",CI),Distance(h,79,actual[i],22,3).ToString("R",CI),Distance(h,82,actual[i],25,3).ToString("R",CI),Distance(h,85,actual[i],28,3).ToString("R",CI),invalid?"1":"0",taskError.ToString("R",CI),f.target!=null&&i>=switchFrame?"1":"0"}));
        }
        r.targetTrackingError/=Math.Max(1,r.postSamples);r.targetVelocityError/=Math.Max(1,r.postSamples);
        int count=Math.Max(1,n-2);r.rawFeatureNorm/=count;r.appliedFeatureNorm/=count;r.torsoOrientationErrorDegrees/=count;r.torsoPositionError/=count;r.torsoLinearVelocityError/=count;r.torsoAngularVelocityError/=count;for(int k=0;k<3;k++)r.endpointErrors[k]/=count;return r;
    }
    public AceMatchedMetrics MeasureSelected()
    {
        if(clip==null)throw new InvalidOperationException("Load a clip first");var d=Suite.clips[clipIndex];float old=Position;
        var csv=new List<string>{"model,frame,seconds,predicted_feature_norm,actual_geometry_feature_norm,left_hand_error,right_hand_error,head_error,raw_limit_violation,selected_hand_target_error,post_switch"};
        var r=new AceMatchedMetrics{trajectory=d.trajectory,terminationReason=d.terminationReason,bestSha=Suite.bestSha,lastSha=Suite.lastSha,sourceStartSeconds=d.sourceStartSeconds,sourceEndSeconds=d.sourceEndSeconds,middleLabel=Suite.middleLabel,rightLabel=Suite.rightLabel};
        r.best=MeasureModel(bestRig,true,csv);r.last=MeasureModel(lastRig,false,csv);reports[clipIndex]=r;Metrics=r;
        File.WriteAllText(Path.Combine(directory,"clip_"+clipIndex+"_unity_metrics.json"),JsonUtility.ToJson(r,true));File.WriteAllLines(Path.Combine(directory,"clip_"+clipIndex+"_unity_metrics.csv"),csv);ApplyTime(old);return r;
    }
    public void MeasureAll(){int old=clipIndex;float time=Position;bool wasPlaying=playing;playing=false;for(int i=0;i<Suite.clips.Length;i++){clipIndex=i;clip=ReadClip(i);MeasureSelected();}SelectClip(old);ApplyTime(time);playing=wasPlaying;Status="Saved Unity geometry JSON/CSV reports beside comparison_suite.json";}
    void Update()
    {
        if(view){bool probe=Suite!=null&&!string.IsNullOrEmpty(Suite.goalDescription);float panel=probe?285:245;if(!string.IsNullOrEmpty(speedOnlySuitePath)&&!string.IsNullOrEmpty(accelerationSuitePath))panel+=26;if(!string.IsNullOrEmpty(originalHumanSuitePath))panel+=44;float h=Mathf.Clamp((Screen.height-panel)/Mathf.Max(1,Screen.height),.2f,1);view.rect=new Rect(0,0,1,h);view.orthographicSize=Mathf.Max(10,24/Mathf.Max(.1f,Screen.width/(Screen.height*h)));if(probe){var center=new Vector3(0,7,0);view.transform.position=center+Quaternion.Euler(0,viewAngle,0)*new Vector3(0,0,-45);view.transform.LookAt(center);}}
        if(playing&&clip!=null){ApplyTime(Position+Time.unscaledDeltaTime*speed);if(Position>=clip.frames[clip.frames.Length-1].timestamp)playing=false;}
    }
    void Release(){if(ownsBest&&bestRig)bestRig.controller.EndExternalControl();if(ownsLast&&lastRig)lastRig.controller.EndExternalControl();ownsBest=ownsLast=false;}
    void OnDisable(){playing=false;Release();}
    void OnDestroy(){if(boneMaterial)DestroyImmediate(boneMaterial);if(targetMaterial)DestroyImmediate(targetMaterial);}
    string Stats(AceGeometryMetrics r)
    {
        if(clip!=null&&clip.frames[0].target!=null){var d=Suite.clips[clipIndex];float delay=r.update>0?d.ganResponseDelay:d.searchResponseDelay;string response=!d.hasResponseMetric?"unchecked":delay<0?"not detected":delay.ToString("F2")+" s";return (r.update>0?"Iteration "+r.update:"Frozen prior; optimized latent codes")+"\nPost-switch target error: "+r.targetTrackingError.ToString("F3")+" | velocity error: "+r.targetVelocityError.ToString("F3")+"\nPost limits / speed / accel violations: "+r.postRawLimitFrames+" / "+r.postSpeedViolationTransitions+" / "+(d.hasAccelerationCheck?r.postAccelerationViolationTransitions.ToString():"unchecked")+"\nPeak accel: "+r.maxPostAccelerationDegrees.ToString("F0")+" deg/s^2 | response: "+response;}
        return "Iteration "+r.update+" | raw limit frames "+r.rawLimitFrames+" / "+r.frames+"\nPredicted / actual feature norm: "+r.rawFeatureNorm.ToString("F3")+" / "+r.appliedFeatureNorm.ToString("F3")+"\nActual hand L / R / head errors: "+r.endpointErrors[0].ToString("F3")+" / "+r.endpointErrors[1].ToString("F3")+" / "+r.endpointErrors[2].ToString("F3");
    }
    void OnGUI()
    {
        bool probe=Suite!=null&&!string.IsNullOrEmpty(Suite.goalDescription);
        bool modes=!string.IsNullOrEmpty(speedOnlySuitePath)&&!string.IsNullOrEmpty(accelerationSuitePath);
        bool humanModes=!string.IsNullOrEmpty(originalHumanSuitePath)&&!string.IsNullOrEmpty(halfHumanSuitePath)&&!string.IsNullOrEmpty(quarterHumanSuitePath);
        GUILayout.BeginArea(new Rect(8,6,Screen.width-16,(probe?275:234)+(modes?26:0)+(humanModes?44:0)),GUI.skin.box);GUILayout.Label((Suite!=null&&!string.IsNullOrEmpty(Suite.title)?Suite.title:"BEAT2 human / GAN best / GAN last")+" — "+Status);
        if(Suite==null){suitePath=GUILayout.TextField(suitePath);if(GUILayout.Button("Load matched comparison"))try{Load();}catch(Exception e){Status=e.Message;}GUILayout.EndArea();return;}
        if(modes){int chosenMode=GUILayout.Toolbar(constraintMode,new[]{"Speed limits only","Speed + collector acceleration envelope"});if(chosenMode!=constraintMode){SelectConstraintMode(chosenMode);GUILayout.EndArea();return;}}
        if(humanModes){int chosenSpeed=GUILayout.Toolbar(humanSpeedMode,new[]{"Human input 1x (original)","Human input 0.5x (regenerated GAN)","Human input 0.25x (regenerated GAN)"});if(chosenSpeed!=humanSpeedMode){SelectHumanSpeed(chosenSpeed);GUILayout.EndArea();return;}}
        var labels=new string[Suite.clips.Length];for(int i=0;i<labels.Length;i++)labels[i]=Suite.clips[i].label;int selected=GUILayout.Toolbar(clipIndex,labels);if(selected!=clipIndex)SelectClip(selected);
        GUILayout.BeginHorizontal();if(GUILayout.Button(playing?"Pause":"Play",GUILayout.Width(80)))playing=!playing;if(GUILayout.Button("Restart",GUILayout.Width(80))){playing=false;ApplyTime(0);}GUILayout.Label((probe?"Speed ":humanModes?"View speed ":"Playback speed ")+speed.ToString("F1")+"x",GUILayout.Width(probe?90:140));speed=GUILayout.HorizontalSlider(speed,.1f,2,GUILayout.Width(probe?100:160));if(probe){GUILayout.Label("View",GUILayout.Width(35));viewAngle=GUILayout.HorizontalSlider(viewAngle,-35,35,GUILayout.Width(70));}if(GUILayout.Button("Measure all clips / save reports"))MeasureAll();GUILayout.EndHorizontal();
        float chosen=GUILayout.HorizontalSlider(Position,0,clip.frames[clip.frames.Length-1].timestamp);if(Math.Abs(chosen-Position)>1e-5){playing=false;ApplyTime(chosen);}var d=Suite.clips[clipIndex];float inputSpeed=Suite.humanSpeed>0?Suite.humanSpeed:1;GUILayout.Label(Position.ToString("F2")+" s | source "+(d.sourceStartSeconds+Position*inputSpeed).ToString("F2")+" s | Shared 30 Hz timeline. Both robots start identically. "+(probe?"Post-switch":"Full clip")+" metrics below; smaller error is better.");
        if(humanModes)GUILayout.Label("Human input "+inputSpeed.ToString("0.##")+"x: same poses, stretched time and recomputed velocities. GAN outputs regenerated. View speed only changes display timing.");
        if(probe)GUILayout.Label("Switch at "+d.switchTime.ToString("F2")+" s: "+(Position<d.switchTime?"SHARED GAN PREFIX":"SEARCH ACTIVE")+" | Motion = offset-corrected hand movement; absolute = human hand position. Metrics cover post-switch only.");
        string humanLabel=probe?"LEFT: held-out BEAT2 skeleton\nActive turn at "+d.activeSwitchSeconds.ToString("F2")+" s ("+d.turnDegrees.ToString("F0")+" deg)\nYellow = "+(d.targetHand==0?"left":"right")+" human hand; green = robot target\nJoint-space search reference error: "+d.oraclePositionError.ToString("F3"):"LEFT: held-out BEAT2 skeleton\nPelvis anchored; full pelvis-relative motion\nSpine3 is the hand/head reference\nBody length normalized in measurements";
        GUILayout.BeginHorizontal();float w=(Screen.width-40)/3f;GUILayout.Label(humanLabel,GUILayout.Width(w));GUILayout.Label("MIDDLE: "+(Suite.middleLabel??"best.pt")+"\n"+Stats(Metrics.best),GUILayout.Width(w));GUILayout.Label("RIGHT: "+(Suite.rightLabel??"last.pt")+"\n"+Stats(Metrics.last),GUILayout.Width(w));GUILayout.EndHorizontal();
        if(probe)GUILayout.Label(Suite.goalDescription);
        GUILayout.Label("Actual errors use applied Unity geometry; spatial units are reference lengths. Display clamps angles; raw feedback remains unchanged. Human drawing scale is cosmetic.");GUILayout.EndArea();
    }
}
