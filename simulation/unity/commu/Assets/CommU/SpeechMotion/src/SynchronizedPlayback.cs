using System;
using System.Collections;
using CommU.Hardware;
using UnityEngine;
using UnityEngine.Networking;

namespace CommU.SpeechMotion
{
/// <summary>Owns audio/DSP timing, initial pose transitions, seeking and replay.</summary>
public sealed class SynchronizedPlayback : IDisposable
{
    private static readonly float[] JointSpeeds = { 45, 45, 90, 90, 90, 90, 30, 30, 30 };
    private readonly MonoBehaviour host;
    private readonly DirectIkComparison preview;
    private readonly FacialPreview facial;
    private readonly AudioSource speech;
    private readonly Action<string> setStatus;
    private readonly HardwareBodyPlayback hardware;
    private readonly Func<BodyMotionPlan> buildHardwarePlan;
    private BodyMotionPlan hardwarePlan;
    private AudioMouthPlan mouthPlan;
    private readonly IRobotSpeakerPlayback speaker;
    private readonly Func<AudioClip, AudioMouthPlan> buildMouthPlan;
    private bool UseRobotSpeaker => hardware?.Enabled == true && speaker?.Enabled == true;
    private string reportedHardwareError;
    private Coroutine transition;
    private double startDsp;
    private float startOffset;

    public float Position { get; private set; }
    public bool IsPlaying { get; private set; }
    public bool IsPreparing { get; private set; }
    public bool HasAudio => speech && speech.clip;
    public string Error { get; private set; }

    public SynchronizedPlayback(MonoBehaviour host, DirectIkComparison preview,
                                FacialPreview facial, Action<string> setStatus,
                                HardwareBodyPlayback hardware = null,
                                Func<BodyMotionPlan> buildHardwarePlan = null,
                                IRobotSpeakerPlayback speaker = null,
                                Func<AudioClip, AudioMouthPlan> buildMouthPlan = null)
    {
        this.host = host;
        this.preview = preview;
        this.facial = facial;
        this.setStatus = setStatus;
        this.hardware = hardware;
        this.speaker = speaker;
        this.buildMouthPlan = buildMouthPlan;
        this.buildHardwarePlan = buildHardwarePlan;
        speech = host.gameObject.AddComponent<AudioSource>();
        speech.playOnAwake = false;
        speech.spatialBlend = 0;
    }

    public IEnumerator LoadAudio(string path)
    {
        Error = null;
        using (var request =
                   UnityWebRequestMultimedia.GetAudioClip(new Uri(path).AbsoluteUri, AudioType.WAV))
        {
            yield return request.SendWebRequest();
            if (request.result != UnityWebRequest.Result.Success)
            {
                Error = "Cannot load generated speech: " + request.error;
                yield break;
            }
            if (speech.clip)
                UnityEngine.Object.Destroy(speech.clip);
            speech.clip = DownloadHandlerAudioClip.GetContent(request);
        }
        if (Mathf.Abs(speech.clip.length - preview.Duration) > .04f)
        {
            Error = "Speech and motion durations disagree.";
            yield break;
        }
        Position = 0;
    }

    public void Tick()
    {
        speaker?.Tick();
        if (UseRobotSpeaker && IsPlaying && speaker.Error != null &&
            speaker.Error != reportedHardwareError)
        {
            reportedHardwareError = speaker.Error;
            Pause();
            hardware.SetEnabled(false);
            setStatus(reportedHardwareError);
            return;
        }
        hardware?.Tick(AudioSettings.dspTime);
        if (hardware?.Error != null && hardware.Error != reportedHardwareError)
        {
            reportedHardwareError = hardware.Error;
            Pause();
            setStatus(reportedHardwareError);
            return;
        }
        if (!IsPlaying)
            return;
        Position = Mathf.Clamp(startOffset + (float)(AudioSettings.dspTime - startDsp), startOffset,
                               preview.Duration);
        preview.SetFrame(Mathf.RoundToInt(Position * preview.Clip.hz));
        if (hardware?.Enabled == true && hardwarePlan != null)
        {
            var pose = hardwarePlan.UnityPose(Position);
            if (UseRobotSpeaker && mouthPlan != null)
                pose[13] = mouthPlan.UnityAngle(Position);
            preview.RobotRig.controller.ApplyExternalPose(pose);
        }
        facial.Synchronize(Position);
        if (Position < preview.Duration)
            return;
        speech.Stop();
        // Let aplay drain naturally: unmeasured device latency must not truncate the last word.
        hardware?.Pause();
        facial.Pause();
        facial.Seek(Position);
        IsPlaying = false;
        setStatus("Playback finished. Replay, or enter another sentence.");
    }

    public void Play()
    {
        if (!HasAudio)
            return;
        if (IsPlaying || IsPreparing)
            return;
        if (hardware?.Enabled == true)
        {
            BeginTransition();
            return;
        }
        StartTimeline();
    }

    private void StartTimeline()
    {
        speech.Stop();
        speech.time = Mathf.Min(Position, Mathf.Max(0, speech.clip.length - .001f));
        startOffset = Position;
        startDsp = UseRobotSpeaker ? speaker.StartDsp : AudioSettings.dspTime + .1;
        if (hardware?.Enabled == true)
        {
            try
            {
                hardware.Start(startDsp, Position);
            }
            catch (Exception error)
            {
                speaker?.Stop();
                setStatus(error.Message);
                return;
            }
        }
        if (!UseRobotSpeaker)
            speech.PlayScheduled(startDsp);
        facial.Play(Position);
        IsPlaying = true;
        setStatus(UseRobotSpeaker ? "Playing through the robot speaker with body and mouth motion."
                                  : "Playing speech and EMAGE motion.");
    }

    public void Pause()
    {
        CancelTransition();
        speaker?.Stop();
        hardware?.Pause();
        if (IsPlaying)
            Position = Mathf.Clamp(startOffset + (float)(AudioSettings.dspTime - startDsp),
                                   startOffset, preview.Duration);
        IsPlaying = false;
        if (speech)
            speech.Stop();
        facial.Pause();
    }

    public void Replay()
    {
        if (!HasAudio)
            return;
        Pause();
        CancelTransition();
        Position = 0;
        BeginTransition();
    }

    private void BeginTransition()
    {
        if (hardware?.Enabled == true)
        {
            if (hardware.Busy || speaker?.Busy == true)
            {
                setStatus("Wait for the last issued hardware movement to finish.");
                return;
            }
            try
            {
                hardwarePlan = buildHardwarePlan();
                mouthPlan = UseRobotSpeaker ? buildMouthPlan(speech.clip) : null;
                reportedHardwareError = null;
            }
            catch (Exception error)
            {
                hardware.SetEnabled(false);
                setStatus("Hardware playback blocked: " + error.Message);
                return;
            }
        }
        transition = host.StartCoroutine(TransitionToStart());
    }

    public void Seek(float time)
    {
        Pause();
        CancelTransition();
        Position = Mathf.Clamp(time, 0, preview.Duration);
        preview.SetFrame(Mathf.RoundToInt(Position * preview.Clip.hz));
        if (hardware?.Enabled == true)
        {
            var pose = (float[])preview.RobotRig.controller.JointAngles.Clone();
            Array.Clear(pose, 9, 5);
            preview.RobotRig.controller.ApplyExternalPose(pose);
        }
        facial.Seek(Position);
    }

    public void CancelTransition()
    {
        if (transition != null)
            host.StopCoroutine(transition);
        transition = null;
        IsPreparing = false;
    }

    private IEnumerator TransitionToStart()
    {
        IsPreparing = true;
        setStatus("Moving CommU to the starting pose…");
        var start = (float[])preview.RobotRig.controller.JointAngles.Clone();
        int frame = Mathf.Clamp(Mathf.RoundToInt(Position * preview.Clip.hz), 0,
                                preview.Clip.frames.Length - 1);
        var goal = (float[])preview.Clip.frames[frame].angles.Clone();
        if (preview.armsOnly)
            goal[0] = goal[1] = goal[6] = goal[7] = goal[8] = 0;
        if (preview.excludeHeadMotion)
            goal[6] = goal[7] = goal[8] = 0;
        float duration = .35f;
        for (int i = 0; i < JointSpeeds.Length; i++)
            duration = Mathf.Max(duration, 1.5f * Mathf.Abs(goal[i] - start[i]) / JointSpeeds[i]);
        if (UseRobotSpeaker)
        {
            setStatus("Preparing the robot speaker…");
            yield return speaker.Prepare(speech.clip, Position);
            if (speaker.Error != null)
            {
                speaker.Stop();
                hardware.SetEnabled(false);
                IsPreparing = false;
                transition = null;
                setStatus("Robot speaker: " + speaker.Error);
                yield break;
            }
        }
        if (hardware?.Enabled == true)
        {
            yield return hardware.Prepare(hardwarePlan, Position, mouthPlan);
            if (!hardware.Enabled)
            {
                speaker?.Stop();
                IsPreparing = false;
                transition = null;
                setStatus(hardware.Error ?? hardware.Status);
                yield break;
            }
            goal = hardwarePlan.UnityPose(Position);
            duration = Mathf.Max(duration, hardware.PreparationDuration);
        }
        float began = Time.unscaledTime;
        while (Time.unscaledTime - began < duration || hardware?.Busy == true)
        {
            float t = Mathf.SmoothStep(0, 1, (Time.unscaledTime - began) / duration);
            var pose = new float[14];
            for (int i = 0; i < pose.Length; i++)
                pose[i] = Mathf.Lerp(start[i], goal[i], t);
            preview.RobotRig.controller.ApplyExternalPose(pose);
            yield return null;
        }
        preview.SetFrame(frame);
        if (hardware?.Enabled == true)
            preview.RobotRig.controller.ApplyExternalPose(goal);
        if (UseRobotSpeaker)
        {
            setStatus("Starting robot speech and motion…");
            yield return speaker.Schedule();
            if (speaker.Error != null)
            {
                speaker.Stop();
                hardware.SetEnabled(false);
                IsPreparing = false;
                transition = null;
                setStatus("Robot speaker: " + speaker.Error);
                yield break;
            }
        }
        IsPreparing = false;
        transition = null;
        StartTimeline();
    }

    public void Dispose()
    {
        CancelTransition();
        Pause();
        if (speech && speech.clip)
            UnityEngine.Object.Destroy(speech.clip);
    }
}
}
