using System;
using System.Collections;
using CommU.JointCheck;
using UnityEngine;

namespace CommU.Hardware
{
/// <summary>One in-flight body request, no queued frames or automatic retries.</summary>
public sealed class HardwareBodyPlayback : IDisposable
{
    public const double MaximumLateness = .15;
    private readonly MonoBehaviour host;
    private readonly ICommUJointTransport transport;
    private readonly Func<double> clock;
    private readonly string endpoint;
    private BodyMotionPlan plan;
    private AudioMouthPlan mouth;
    private bool mouthClosing;
    private double pendingSince, pendingLimit, settleUntil, startDsp;
    private float nextPosition, startOffset;
    private bool streaming, idleDisabled, disposed, prepared;
    private int epoch;

    public bool Enabled { get; private set; }
    public bool Sending { get; private set; }
    public bool Busy => Sending || mouthClosing || clock() < settleUntil;
    public string Error { get; private set; }
    public string Status { get; private set; } = "Preview only. Hardware output disabled.";
    public float PreparationDuration { get; private set; }

    public HardwareBodyPlayback(MonoBehaviour host, string address,
                                ICommUJointTransport replacement = null, Func<double> clock = null)
    {
        this.host = host;
        endpoint = CommUJointTransport.Endpoint(address);
        transport = replacement ?? new CommUJointTransport();
        this.clock = clock ?? (() => Time.realtimeSinceStartupAsDouble);
    }

    public bool SetEnabled(bool value)
    {
        if (disposed || (value && Busy))
            return false;
        Pause();
        Enabled = value;
        if (value)
            Error = null;
        idleDisabled = false;
        Status = value
                     ? "Hardware enabled. Play sends body motion; physical position is unmeasured."
                     : "Hardware disabled. An issued movement may finish.";
        return true;
    }

    public IEnumerator Prepare(BodyMotionPlan value, float position,
                               AudioMouthPlan mouthPlan = null)
    {
        if (!Enabled || disposed)
            yield break;
        if (Busy)
        {
            Fail("Wait for the issued hardware movement to finish before playing again.");
            yield break;
        }
        int operation = ++epoch;
        prepared = streaming = false;
        plan = value ?? throw new ArgumentNullException(nameof(value));
        mouth = mouthPlan;
        if (!idleDisabled)
        {
            yield return host.StartCoroutine(Deliver(CommUJointCommands.IdleOff()));
            if (!Enabled || operation != epoch)
                yield break;
            idleDisabled = true;
        }
        var command = plan.Preparation(position, out float duration);
        if (mouth != null)
        {
            command = mouth.Preparation(command, position);
            duration = Mathf.Max(duration, mouth.TravelTime(position));
        }
        PreparationDuration = duration;
        yield return host.StartCoroutine(Deliver(command.Json, duration));
        if (!Enabled || operation != epoch)
            yield break;
        prepared = true;
        Status =
            "Moving body to the playback pose; allowing travel from an unknown physical position.";
    }

    public void Start(double dspTime, float position)
    {
        if (!Enabled || Busy || plan == null || !prepared)
            throw new InvalidOperationException("Hardware playback has not finished preparation.");
        startDsp = dspTime;
        startOffset = nextPosition = position;
        prepared = false;
        streaming = true;
        Status = "Playing body motion. Preview estimates commanded position.";
    }

    public void Tick(double dspTime)
    {
        if (disposed || !Enabled)
            return;
        if (Sending && clock() - pendingSince > pendingLimit)
        {
            Fail(
                "Hardware response exceeded the playback deadline; delivery is uncertain. No retry sent.");
            return;
        }
        if (!streaming)
            return;
        double due = startDsp + nextPosition - startOffset;
        if (dspTime < due)
            return;
        if (dspTime - due > MaximumLateness)
        {
            Fail("Hardware playback fell behind the audio clock. No catch-up commands sent.");
            return;
        }
        if (Sending)
            return;
        if (nextPosition >= plan.Duration - .00001f)
        {
            streaming = false;
            Status = "Body playback finished. Physical position is unmeasured.";
            return;
        }
        float end = Mathf.Min(plan.Duration, nextPosition + BodyMotionPlan.CommandInterval);
        BodyPoseCommand command;
        try
        {
            command = plan.Segment(nextPosition, end);
            if (mouth != null)
                command = mouth.Segment(command, nextPosition, end);
        }
        catch (Exception error)
        {
            Fail(error.Message);
            return;
        }
        nextPosition = end;
        if (command != null)
        {
            host.StartCoroutine(
                Deliver(command.Json, BodyMotionPlan.CommandInterval, MaximumLateness));
        }
    }

    public void Pause()
    {
        if (mouthClosing && mouth == null && !streaming && !prepared)
            return;
        epoch++;
        var close = mouth?.CloseCommand;
        float closeDuration = mouth?.TravelTime(0) ?? 0;
        mouth = null;
        prepared = streaming = false;
        if (close != null && Enabled && !disposed && host.isActiveAndEnabled)
        {
            mouthClosing = true;
            host.StartCoroutine(CloseMouth(epoch, close.Json, closeDuration));
        }
        // Direct MoveMultiInfo commands have no verified servo-stop operation.
        // Do not send cancel_gesture: this path does not submit a gesture.
        Status = "Body dispatch paused. The last issued target may still complete.";
    }

    private IEnumerator CloseMouth(int operation, string command, float duration)
    {
        try
        {
            while (Sending && operation == epoch && !disposed)
                yield return null;
            if (operation == epoch && !disposed && Error == null)
                yield return host.StartCoroutine(Deliver(command, duration));
        }
        finally
        {
            mouthClosing = false;
        }
    }

    private IEnumerator Deliver(string json, double movementDuration = 0, double deadline = 5)
    {
        Sending = true;
        pendingSince = clock();
        pendingLimit = deadline;
        settleUntil = Math.Max(settleUntil, clock() + movementDuration);
        try
        {
            bool replied = false;
            IEnumerator request = null;
            string startError = null;
            try
            {
                request = transport.Send(
                    endpoint, json,
                    (ok, reply) =>
                    {
                        replied = true;
                        if (!ok)
                            Fail("Hardware request failed; delivery is uncertain. " + reply);
                    });
            }
            catch (Exception error)
            {
                startError = error.Message;
            }
            if (startError != null || request == null)
            {
                Fail("Hardware request could not start: " + startError);
                yield break;
            }
            try
            {
                while (true)
                {
                    bool more = false;
                    object current = null;
                    string deliveryError = null;
                    try
                    {
                        more = request.MoveNext();
                        if (more)
                            current = request.Current;
                    }
                    catch (Exception error)
                    {
                        deliveryError = error.Message;
                    }
                    if (deliveryError != null)
                    {
                        Fail("Hardware transport failed; delivery is uncertain. " + deliveryError);
                        yield break;
                    }
                    if (!more)
                        break;
                    yield return current;
                }
            }
            finally
            {
                (request as IDisposable)?.Dispose();
            }
            if (!replied)
                Fail("Hardware transport completed without a delivery result.");
            else if (clock() - pendingSince > deadline)
                Fail(
                    "Hardware response exceeded the playback deadline; delivery is uncertain. No retry sent.");
        }
        finally
        {
            settleUntil = Math.Max(settleUntil, clock() + movementDuration);
            Sending = false;
        }
    }

    private void Fail(string message)
    {
        Error = message;
        epoch++;
        prepared = false;
        mouth = null;
        Enabled = streaming = idleDisabled = false;
        Status = message;
    }

    public void Dispose()
    {
        Pause();
        Enabled = false;
        disposed = true;
        (transport as IDisposable)?.Dispose();
    }
}
}
