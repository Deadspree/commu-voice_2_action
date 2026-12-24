using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Text;
using UnityEngine;

namespace CommU.SpeechMotion
{
/// <summary>Owns one Python process, its logs, status polling, and cancellation.</summary>
public sealed class GenerationSession : IDisposable
{
    private readonly ConcurrentQueue<string> logLines = new ConcurrentQueue<string>();
    private Process process;
    private float nextPoll;
    private string lastStage;

    public bool IsRunning => process != null;
    public string JobFolder { get; private set; }
    public string Message { get; private set; }
    public string BodyMessage { get; private set; }
    public string FaceMessage { get; private set; }

    public void Start(string projectRoot, string interpreter, EmageSentenceRequest request)
    {
        if (IsRunning)
            throw new InvalidOperationException("Generation is already running.");
        if (!File.Exists(interpreter))
            throw new FileNotFoundException("The installed EMAGE Python environment is missing",
                                            interpreter);

        JobFolder = Path.Combine(projectRoot, "outputs/emage_sentence",
                                 DateTime.UtcNow.ToString("yyyyMMddTHHmmssfffZ") + "_" +
                                     Guid.NewGuid().ToString("N").Substring(0, 8));
        Directory.CreateDirectory(JobFolder);
        string requestPath = Path.Combine(JobFolder, "request.json");
        File.WriteAllText(requestPath, JsonUtility.ToJson(request, true), new UTF8Encoding(false));
        var startInfo = new ProcessStartInfo { FileName = interpreter,
                                               Arguments = "-u -m commu_motion --project-root " +
                                                           Quote(projectRoot) + " --request " +
                                                           Quote(requestPath),
                                               WorkingDirectory = projectRoot,
                                               UseShellExecute = false,
                                               CreateNoWindow = true,
                                               RedirectStandardOutput = true,
                                               RedirectStandardError = true };
        startInfo.EnvironmentVariables["LANG"] = "en_US.UTF-8";
        startInfo.EnvironmentVariables["LC_ALL"] = "en_US.UTF-8";
        startInfo.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
        // Both logical Python packages are registered against their flat src folders.
        // Keep the repository available for the existing MediaPipe tracker imports.
        string inheritedPaths = startInfo.EnvironmentVariables["PYTHONPATH"];
        startInfo.EnvironmentVariables["PYTHONPATH"] =
            string.IsNullOrEmpty(inheritedPaths)
                ? projectRoot
                : projectRoot + Path.PathSeparator + inheritedPaths;
        process = new Process { StartInfo = startInfo };
        process.OutputDataReceived += OnOutput;
        process.ErrorDataReceived += OnOutput;
        try
        {
            if (!process.Start())
                throw new InvalidOperationException("Could not start motion generation.");
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
        }
        catch
        {
            ReleaseProcess();
            throw;
        }
        Message = "Preparing shared audio for the motion workers…";
        BodyMessage = "Body worker: waiting for audio.";
        FaceMessage =
            request.includeFace ? "Facial worker: waiting for audio." : "Facial motion disabled.";
        lastStage = null;
        nextPoll = 0;
    }

    /// <summary>Returns true exactly once when this job has exited.</summary>
    public bool Poll(float now, out bool succeeded)
    {
        succeeded = false;
        if (!IsRunning)
            return false;
        FlushLogs();
        if (now >= nextPoll)
        {
            nextPoll = now + .25f;
            ReadStatus();
        }
        if (!process.HasExited)
            return false;
        process.WaitForExit(); // Drain asynchronous stdout/stderr before releasing the process.
        int exitCode = process.ExitCode;
        FlushLogs();
        ReleaseProcess();
        succeeded = exitCode == 0 && File.Exists(Path.Combine(JobFolder, "result.json"));
        if (!succeeded && lastStage != "error")
            Message = "Generation failed. See backend.log in the output folder.";
        return true;
    }

    private void ReadStatus()
    {
        string path = Path.Combine(JobFolder, "status.json");
        if (!File.Exists(path))
            return;
        try
        {
            var status = JsonUtility.FromJson<EmageSentenceStatus>(File.ReadAllText(path));
            Message = status.message;
            lastStage = status.stage;
            if (status.bodyMessage != null)
                BodyMessage = "Body: " + status.bodyMessage;
            if (status.faceMessage != null)
                FaceMessage = "Face: " + status.faceMessage;
        }
        catch (IOException)
        { /* Atomic publication may race file observation. Retry next poll. */
        }
    }

    public bool Cancel()
    {
        if (!IsRunning)
            return false;
        try
        {
            bool signalled = false;
            string path = Path.Combine(JobFolder, "process_group.json");
            if (!process.HasExited && File.Exists(path))
            {
                var group = JsonUtility.FromJson<EmageSentenceGroup>(File.ReadAllText(path));
                if (group.pid == process.Id && group.pgid == process.Id)
                {
                    using (var killer = Process.Start(new ProcessStartInfo {
                        FileName = "/bin/kill", Arguments = "-TERM -" + process.Id,
                        UseShellExecute = false, CreateNoWindow = true
                    })) killer.WaitForExit(1000);
                    signalled = true;
                }
            }
            // A startup cancellation must not wait while new workers are spawned.
            if (!signalled && !process.HasExited)
                process.Kill();
            // Give the coordinator time to stop and reap its independent worker groups.
            if (!process.WaitForExit(3000))
                process.Kill();
        }
        catch (InvalidOperationException)
        {
        }
        finally
        {
            ReleaseProcess();
            FlushLogs();
        }
        Message = "Generation cancelled. Saved jobs remain available.";
        return true;
    }

    private void OnOutput(object sender, DataReceivedEventArgs args)
    {
        if (args.Data != null)
            logLines.Enqueue(args.Data);
    }

    private void FlushLogs()
    {
        if (string.IsNullOrEmpty(JobFolder))
            return;
        var text = new StringBuilder();
        while (logLines.TryDequeue(out string line))
            text.AppendLine(line);
        if (text.Length > 0)
            File.AppendAllText(Path.Combine(JobFolder, "backend.log"), text.ToString());
    }

    private void ReleaseProcess()
    {
        if (process == null)
            return;
        process.OutputDataReceived -= OnOutput;
        process.ErrorDataReceived -= OnOutput;
        process.Dispose();
        process = null;
    }

    private static string Quote(string value) =>
        "\"" + value.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
    public void Dispose() => Cancel();
}
}
