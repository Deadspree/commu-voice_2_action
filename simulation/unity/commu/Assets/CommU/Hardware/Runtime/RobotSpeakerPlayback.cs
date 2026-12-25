using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

namespace CommU.Hardware
{
public interface IRobotSpeakerPlayback : IDisposable
{
    bool Enabled { get; set; }
    float Volume { get; set; }
    bool Busy { get; }
    string Error { get; }
    string Status { get; }
    double StartDsp { get; }
    IEnumerator Prepare(AudioClip audio, float position);
    IEnumerator Schedule();
    void Tick();
    void OpenLogin();
    void Stop();
}

/// <summary>Copies temporary audio and launches existing aplay. Installs no robot code.</summary>
public sealed class RobotSpeakerPlayback : IRobotSpeakerPlayback
{
    public const float LeadIn = .6f;
    private readonly string destination;
    private readonly string socket;
    private readonly float startAdjustment;
    private Process transfer, playback, cleanup;
    private double cleanupDeadline;
    private readonly struct Message
    {
        public readonly string Text;
        public readonly long Received;
        public Message(string text)
        {
            Text = text;
            Received = Stopwatch.GetTimestamp();
        }
    }
    private readonly ConcurrentQueue<Message> messages = new ConcurrentQueue<Message>();
    private readonly ConcurrentQueue<string> diagnostics = new ConcurrentQueue<string>();
    private string localFile, remoteFile;
    private bool prepared, launched, ended;
    private int epoch;
    private double stopDeadline;
    private float remainingDuration;
    public bool Enabled { get; set; }
    private float volume = 1;
    public float Volume
    {
        get => volume;
        set {
            if (float.IsNaN(value) || float.IsInfinity(value) || value < 0 || value > 1)
                throw new ArgumentOutOfRangeException(nameof(value),
                                                      "Robot volume must be between 0 and 1.");
            volume = value;
        }
    }
    public bool Completed => ended;
    public bool Busy => transfer != null || cleanup != null || (playback != null && !ended);
    public string Error { get; private set; }
    public string Status { get; private set; } = "Robot speaker selected. SSH login required.";
    public double StartDsp { get; private set; }

    public static string SocketFor(string address,
                                   string user) => "/tmp/commu-speaker-" + Environment.UserName +
                                                   "/" + user + "-" +
                                                   new Uri(address).Host.Replace(':', '_') +
                                                   ".sock";

    public RobotSpeakerPlayback(string address, string user, string controlPath, float adjustment)
    {
        var uri = new Uri(address);
        if (string.IsNullOrEmpty(user) ||
            !System.Text.RegularExpressions.Regex.IsMatch(user, @"\A[a-zA-Z0-9_-]+\z"))
            throw new ArgumentException("Invalid SSH username.");
        destination = user + "@" + uri.Host;
        socket = string.IsNullOrEmpty(controlPath) ? SocketFor(address, user) : controlPath;
        if (socket.Length > 95 || !Path.IsPathRooted(socket))
            throw new ArgumentException("SSH control socket needs a short absolute path.");
        if (float.IsNaN(adjustment) || float.IsInfinity(adjustment) || Mathf.Abs(adjustment) > .25f)
            throw new ArgumentException("Speaker start adjustment must be within ±250 ms.");
        startAdjustment = adjustment;
    }

    // Local ProcessStartInfo quoting; remote shell values use a different quoting function.
    private static string Arg(string value) =>
        "\"" + value.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
    private static string Sh(string value) => "'" + value.Replace("'", "'\\''") + "'";
    private string SshArguments =>
        "-T -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=1 -o ServerAliveCountMax=2 -S " +
        Arg(socket) + " " + Arg(destination) + " ";

    private Process Launch(string executable, string arguments, bool input)
    {
        var value = new Process { StartInfo = new ProcessStartInfo {
            FileName = executable, Arguments = arguments, UseShellExecute = false,
            CreateNoWindow = true, RedirectStandardInput = input, RedirectStandardOutput = true,
            RedirectStandardError = true
        } };
        value.OutputDataReceived += (sender, args) =>
        {
            if (args.Data != null)
                messages.Enqueue(new Message(args.Data));
        };
        value.ErrorDataReceived += (sender, args) =>
        {
            if (args.Data != null)
                diagnostics.Enqueue(args.Data);
        };
        if (!value.Start())
            throw new IOException("Cannot start " + executable);
        value.BeginOutputReadLine();
        value.BeginErrorReadLine();
        return value;
    }

    public void OpenLogin()
    {
        // Reuse an existing login instead of opening a second background SSH process.
        using (var check = new Process { StartInfo = new ProcessStartInfo {
                   FileName = "/usr/bin/ssh",
                   Arguments = "-S " + Arg(socket) + " -O check " + Arg(destination),
                   UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true,
                   RedirectStandardError = true
               } })
        {
            if (check.Start())
            {
                if (!check.WaitForExit(1000))
                {
                    check.Kill();
                    check.WaitForExit(500);
                }
                else if (check.ExitCode == 0)
                {
                    Status = "SSH speaker login is ready. Press Play with robot output enabled.";
                    return;
                }
            }
        }
        // Terminal handles the password directly; no password enters Unity or a project file.
        string folder = Path.GetDirectoryName(socket);
        Directory.CreateDirectory(folder);
        using (var chmod = Process.Start(
                   new ProcessStartInfo { FileName = "/bin/chmod", Arguments = "700 " + Arg(folder),
                                          UseShellExecute = false, CreateNoWindow = true }))
            chmod.WaitForExit();
        string command = "/usr/bin/ssh -M -N -f -o ControlPersist=600 -o ConnectTimeout=5 -S " +
                         Sh(socket) + " " + Sh(destination);
        string script = "tell application \"Terminal\" to do script \"" +
                        command.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
        using (var process = Process.Start(new ProcessStartInfo { FileName = "/usr/bin/osascript",
                                                                  Arguments = "-e " + Arg(script),
                                                                  UseShellExecute = false,
                                                                  CreateNoWindow = true }))
        {
        }
        Status = "Complete SSH login in Terminal, then press Play. Login is temporary.";
    }

    public IEnumerator Prepare(AudioClip audio, float position)
    {
        int operation = ++epoch;
        Error = null;
        StopProcesses();
        prepared = launched = ended = false;
        stopDeadline = 0;
        while (messages.TryDequeue(out _))
        {
        }
        while (diagnostics.TryDequeue(out _))
        {
        }
        string failure = null;
        try
        {
            if (!audio || audio.channels != 1 || float.IsNaN(position) ||
                float.IsInfinity(position) || position < 0 || position >= audio.length ||
                audio.length - position > 120)
                throw new ArgumentException(
                    "Robot speech requires mono audio and a valid position.");
            remainingDuration = audio.length - position;
            int first = Mathf.RoundToInt(position * audio.frequency);
            var samples = new float[audio.samples];
            if (!audio.GetData(samples, 0))
                throw new IOException("Cannot read speech samples.");
            string id = Guid.NewGuid().ToString("N");
            localFile = Path.Combine(Path.GetTempPath(), "commu-speech-" + id + ".wav");
            remoteFile = "/tmp/commu-speech-" + id + ".wav";
            WriteWave(localFile, samples, first, audio.frequency, Volume);
            transfer =
                Launch("/usr/bin/scp",
                       "-q -o BatchMode=yes -o ConnectTimeout=5 -o ControlPath=" + Arg(socket) +
                           " " + Arg(localFile) + " " + Arg(destination + ":" + remoteFile),
                       false);
        }
        catch (Exception error)
        {
            failure = error.Message;
        }
        if (failure != null)
        {
            Fail(failure);
            StopProcesses();
            yield break;
        }
        Status = "Copying speech to the robot…";
        double deadline = Time.realtimeSinceStartupAsDouble + 15;
        while (!transfer.HasExited && operation == epoch &&
               Time.realtimeSinceStartupAsDouble < deadline)
            yield return null;
        if (operation != epoch)
            yield break;
        if (!transfer.HasExited || transfer.ExitCode != 0)
        {
            Fail(
                "WAV transfer failed. Disable and enable robot output to reconnect if SSH authentication is required.");
            StopProcesses();
            yield break;
        }
        transfer.WaitForExit();
        transfer.Dispose();
        transfer = null;
        if (localFile != null)
        {
            File.Delete(localFile);
            localFile = null;
        }
        try
        {
            playback = Launch("/usr/bin/ssh", SshArguments + Arg(RemoteCommand(remoteFile)), true);
        }
        catch (Exception error)
        {
            failure = error.Message;
        }
        if (failure != null)
        {
            Fail(failure);
            StopProcesses();
            yield break;
        }
        deadline = Time.realtimeSinceStartupAsDouble + 8;
        while (!prepared && Error == null && operation == epoch &&
               Time.realtimeSinceStartupAsDouble < deadline)
            yield return null;
        if (operation != epoch)
            yield break;
        if (!prepared)
        {
            Fail(Error ?? "Robot speaker did not become ready.");
            Stop();
            yield break;
        }
        Status = "Robot WAV loaded; waiting for coordinated playback.";
    }

    public static string RemoteCommand(string path)
    {
        // Single-use remote shell command, not a script installed on the robot. FD 3 preserves
        // stdin for the stop watcher. Only this aplay PID is killed; EOF also stops it.
        return "file=" + Sh(path) + "; player=; watcher=; " +
               "cleanup() { [ -z \"$player\" ] || kill \"$player\" 2>/dev/null; " +
               "[ -z \"$watcher\" ] || kill \"$watcher\" 2>/dev/null; rm -f \"$file\"; }; " +
               "trap cleanup EXIT; trap 'exit 1' HUP INT TERM; " +
               "test -r \"$file\" || exit 2; exec 3<&0; printf 'READY\\n'; " +
               "IFS= read -r go <&3 || exit; test \"$go\" = GO || exit; " +
               "aplay -q -D default \"$file\" </dev/null & player=$!; printf 'STARTED\\n'; " +
               "(IFS= read -r stop <&3; kill \"$player\" 2>/dev/null) & watcher=$!; " +
               "wait \"$player\"; result=$?; player=; " +
               "kill \"$watcher\" 2>/dev/null; wait \"$watcher\" 2>/dev/null; watcher=; " +
               "printf 'ENDED %s\\n' \"$result\"; exit \"$result\"";
    }

    private static void WriteWave(string path, float[] samples, int first, int rate, float gain)
    {
        int silence = Mathf.RoundToInt(rate * LeadIn);
        int frames = samples.Length - first + silence;
        using (var stream = new BinaryWriter(File.Create(path)))
        {
            stream.Write(Encoding.ASCII.GetBytes("RIFF"));
            stream.Write(36 + frames * 2);
            stream.Write(Encoding.ASCII.GetBytes("WAVEfmt "));
            stream.Write(16);
            stream.Write((short)1);
            stream.Write((short)1);
            stream.Write(rate);
            stream.Write(rate * 2);
            stream.Write((short)2);
            stream.Write((short)16);
            stream.Write(Encoding.ASCII.GetBytes("data"));
            stream.Write(frames * 2);
            for (int i = 0; i < silence; i++)
                stream.Write((short)0);
            for (int i = first; i < samples.Length; i++)
            {
                if (float.IsNaN(samples[i]) || float.IsInfinity(samples[i]))
                    throw new IOException("Invalid speech sample.");
                stream.Write(
                    (short)Mathf.RoundToInt(Mathf.Clamp(samples[i], -1, 1) * gain * 32767));
            }
        }
    }

    public IEnumerator Schedule()
    {
        int operation = epoch;
        if (!prepared || playback == null || playback.HasExited)
        {
            Fail("Robot speaker is not prepared.");
            yield break;
        }
        prepared = false;
        string failure = null;
        try
        {
            playback.StandardInput.WriteLine("GO");
            playback.StandardInput.Flush();
        }
        catch (Exception error)
        {
            failure = error.Message;
        }
        if (failure != null)
        {
            Fail(failure);
            StopProcesses();
            yield break;
        }
        double deadline = Time.realtimeSinceStartupAsDouble + 2;
        while (!launched && Error == null && operation == epoch &&
               Time.realtimeSinceStartupAsDouble < deadline)
            yield return null;
        if (operation != epoch)
            yield break;
        if (!launched || Error != null || StartDsp <= AudioSettings.dspTime + .05)
        {
            Fail(Error ?? "Robot speaker start was not confirmed in time.");
            Stop();
            yield break;
        }
        Status = "Robot speaker playing; mouth follows the audio envelope.";
    }

    public void Tick()
    {
        if (cleanup != null &&
            (cleanup.HasExited || Time.realtimeSinceStartupAsDouble > cleanupDeadline))
        {
            if (!cleanup.HasExited)
            {
                cleanup.Kill();
                UnityEngine.Debug.LogWarning(
                    "Temporary robot WAV cleanup timed out; check /tmp after reconnecting.");
            }
            cleanup.WaitForExit();
            if (cleanup.ExitCode != 0)
                UnityEngine.Debug.LogWarning("Temporary robot WAV cleanup was not confirmed.");
            cleanup.Dispose();
            cleanup = null;
        }
        if (playback != null && playback.HasExited)
            playback.WaitForExit(); // Drain asynchronous callbacks before interpreting an exit.
        while (messages.TryDequeue(out Message signal))
        {
            string message = signal.Text;
            if (message == "READY")
                prepared = true;
            else if (message == "STARTED")
            {
                launched = true;
                double callbackDelay =
                    (Stopwatch.GetTimestamp() - signal.Received) / (double)Stopwatch.Frequency;
                StartDsp = AudioSettings.dspTime - callbackDelay + LeadIn + startAdjustment;
            }
            else if (message.StartsWith("ENDED ", StringComparison.Ordinal))
            {
                ended = true;
                Status = stopDeadline > 0 ? "Robot speaker stopped." : "Robot speech finished.";
                if (message != "ENDED 0" && stopDeadline == 0)
                    Fail("Robot aplay failed: " + message);
            }
        }
        if (launched && !ended && stopDeadline == 0 &&
            AudioSettings.dspTime > StartDsp + remainingDuration + 2)
        {
            Fail("Robot audio exceeded its playback deadline.");
            Stop();
        }
        if (playback != null && playback.HasExited && !ended && stopDeadline == 0)
            Fail("Robot speaker disconnected before completion.");
        if (stopDeadline > 0 && (playback == null || playback.HasExited))
        {
            stopDeadline = 0;
            ended = true;
        }
        if (stopDeadline > 0 && Time.realtimeSinceStartupAsDouble > stopDeadline)
        {
            Fail("Speaker stop was not acknowledged; check the robot.");
            StopProcesses();
            stopDeadline = 0;
        }
    }

    public void Stop()
    {
        epoch++;
        prepared = false;
        if (transfer != null)
        {
            StopProcesses();
            return;
        }
        if (playback == null || playback.HasExited || stopDeadline > 0)
            return;
        try
        {
            playback.StandardInput.WriteLine("STOP");
            playback.StandardInput.Flush();
            playback.StandardInput.Close();
            stopDeadline = Time.realtimeSinceStartupAsDouble + 2;
        }
        catch (Exception)
        {
            StopProcesses();
        }
    }
    private void Fail(string message)
    {
        Error = message;
        Status = "Robot speaker: " + message;
        string detail = "";
        while (diagnostics.TryDequeue(out string line))
            detail += line + "\n";
        if (detail.Length > 0)
            UnityEngine.Debug.LogWarning(Status + "\n" + detail);
    }
    private void StopProcesses()
    {
        // Before the playback shell starts, SCP has no remote cleanup trap of its own.
        string orphan = playback == null ? remoteFile : null;
        foreach (var process in new[] { transfer, playback })
        {
            if (process == null)
                continue;
            try
            {
                if (process.StartInfo.RedirectStandardInput)
                    process.StandardInput.Close();
                if (!process.WaitForExit(400))
                    process.Kill();
                process.WaitForExit(500);
            }
            catch (InvalidOperationException)
            {
            }
            process.Dispose();
        }
        transfer = playback = null;
        remoteFile = null;
        if (orphan != null && cleanup == null)
        {
            try
            {
                cleanup = Launch("/usr/bin/ssh", SshArguments + Arg("rm -f " + Sh(orphan)), false);
                cleanupDeadline = Time.realtimeSinceStartupAsDouble + 6;
            }
            catch (Exception error)
            {
                UnityEngine.Debug.LogWarning("Temporary robot WAV cleanup failed: " +
                                             error.Message);
            }
        }
        if (localFile != null)
        {
            File.Delete(localFile);
            localFile = null;
        }
    }
    public void Dispose()
    {
        epoch++;
        StopProcesses();
        if (cleanup != null)
        {
            try
            {
                if (!cleanup.WaitForExit(500))
                    cleanup.Kill();
                cleanup.WaitForExit(500);
            }
            catch (InvalidOperationException)
            {
            }
            cleanup.Dispose();
            cleanup = null;
        }
    }
}
}
