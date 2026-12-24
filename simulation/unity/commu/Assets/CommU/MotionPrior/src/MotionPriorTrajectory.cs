using System;
using UnityEngine;

[Serializable]
public class MotionPriorCollectionConfig
{
    public int seed=42, frameRate=30, pilotFrames=5000, mainFrames=200000, framesPerTrajectory=400, stepsPerUpdate=1;
    public float minimumDuration=1, maximumDuration=4, holdProbability=.15f, minimumHold=.2f, maximumHold=.8f;
    public bool randomReversals=false;
    public float torsoSpeedDegrees=45, armSpeedDegrees=90, headSpeedDegrees=30;
    public void Validate()
    {
        if (frameRate<1 || framesPerTrajectory<3 || pilotFrames<3 || mainFrames<3 || stepsPerUpdate<1 || minimumDuration<=0 || maximumDuration<minimumDuration || minimumHold<0 || maximumHold<minimumHold || holdProbability<0 || holdProbability>1 || torsoSpeedDegrees<=0 || armSpeedDegrees<=0 || headSpeedDegrees<=0)
            throw new ArgumentException("Invalid collection configuration");
    }
}

// An independent seeded trajectory; scalar interpolation never wraps arm angles.
public class MotionPriorTrajectory
{
    readonly System.Random rng;
    readonly MotionPriorCollectionConfig config;
    readonly float[] from=new float[14],to=new float[14],pose=new float[14];
    int step, moveSteps, holdSteps;
    readonly float[] command=new float[9];
    readonly int coverageGroup;
    public MotionPriorTrajectory(MotionPriorCollectionConfig c,int seed)
    {
        config=c;rng=new System.Random(seed);coverageGroup=(int)((uint)seed%5);
        for(int i=0;i<9;i++) pose[i]=config.randomReversals ? 0 : Sample(i);
        if(config.randomReversals) ChooseReversal();else Choose();
    }
    float Uniform(float a,float b) { return a+(b-a)*(float)rng.NextDouble(); }
    float Sample(int i) { var limit=CS_JointLimitDefinition.DefaultLimits[i];return Uniform(limit.Min,limit.Max); }
    void Choose()
    {
        Array.Copy(pose,from,14);Array.Copy(pose,to,14);
        var active=new bool[9];double kind=rng.NextDouble();
        if (kind>=.9) active[rng.Next(9)]=true;
        else
        {
            int[] groups={0,1,2};
            for(int i=2;i>0;i--) {int j=rng.Next(i+1);int tmp=groups[i];groups[i]=groups[j];groups[j]=tmp;}
            int count=kind>=.7 ? 1 : rng.Next(2,4);
            for(int g=0;g<count;g++) for(int i=0;i<9;i++)
                if ((i<2 ? 0 : i<6 ? 1 : 2)==groups[g]) active[i]=true;
        }
        float duration=Uniform(config.minimumDuration,config.maximumDuration);
        for(int i=0;i<9;i++) if(active[i])
        {
            to[i]=Sample(i);float speed=i<2 ? config.torsoSpeedDegrees : i<6 ? config.armSpeedDegrees : config.headSpeedDegrees;
            duration=Mathf.Max(duration,1.875f*Mathf.Abs(to[i]-from[i])/speed);
        }
        moveSteps=Mathf.Max(1,Mathf.CeilToInt(duration*config.frameRate));
        holdSteps=rng.NextDouble()<config.holdProbability ? Mathf.CeilToInt(Uniform(config.minimumHold,config.maximumHold)*config.frameRate) : 0;
        step=0;
    }
    public float[] Next()
    {
        if(step>moveSteps+holdSteps) {if(config.randomReversals) ChooseReversal();else Choose();}
        float u=Mathf.Clamp01((float)step/moveSteps);float a=u*u*u*(10+u*(-15+6*u));
        for(int i=0;i<9;i++) pose[i]=Mathf.LerpUnclamped(from[i],to[i],a);
        step++;return pose;
    }

    void ChooseReversal()
    {
        Array.Copy(pose,from,14);Array.Copy(pose,to,14);
        float duration=Uniform(.4f,2f);
        for(int i=0;i<9;i++)
        {
            bool active=coverageGroup==4 || (i>=2 && i<6 && (coverageGroup>=2 || (coverageGroup==0 ? i<4 : i>=4))) || (coverageGroup==3 && i<2);
            if(!active) continue;
            var limit=CS_JointLimitDefinition.DefaultLimits[i];
            float direction=rng.NextDouble()<.7 && command[i]!=0 ? -Mathf.Sign(command[i]) : (rng.NextDouble()<.5 ? -1 : 1);
            float available=direction>0 ? limit.Max-pose[i] : pose[i]-limit.Min;
            if(available<.05f*(limit.Max-limit.Min)) {direction=-direction;available=direction>0 ? limit.Max-pose[i] : pose[i]-limit.Min;}
            to[i]=pose[i]+direction*Uniform(.1f,1f)*available;command[i]=to[i]-pose[i];
            float speed=i<2 ? config.torsoSpeedDegrees : i<6 ? config.armSpeedDegrees : config.headSpeedDegrees;
            float accel=i<2 ? 180 : i<6 ? 360 : 120;
            duration=Mathf.Max(duration,1.875f*Mathf.Abs(command[i])/speed);
            duration=Mathf.Max(duration,Mathf.Sqrt(5.774f*Mathf.Abs(command[i])/accel));
        }
        moveSteps=Mathf.Max(1,Mathf.CeilToInt(duration*config.frameRate));holdSteps=0;step=0;
    }
}
