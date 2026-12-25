using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Text;
using UnityEngine;

namespace CommU.SpeechMotion
{
/// <summary>Owns one offline Puck worker for this Play session, loaded on first use.</summary>
public sealed class KokoroSpeechSession : IDisposable
{
    [Serializable]
    private sealed class Status
    {
        public string stage;
        public string message;
        public int pid;
    }

    private readonly string projectRoot;
    private readonly ConcurrentQueue<string> lines = new ConcurrentQueue<string>();
    private Process process;
    private float nextPoll;
    public string Folder { get; private set; }
    public string Message { get; private set; } = "Kokoro Puck starts with the first sentence.";

    public KokoroSpeechSession(string projectRoot)
    {
        this.projectRoot = projectRoot;
    }

    public void Start()
    {
        if (process != null && !process.HasExited)
            return;
        Dispose();
        string interpreter = Path.Combine(projectRoot, ".venv-kokoro-tts/bin/python");
        if (!File.Exists(interpreter))
            throw new FileNotFoundException("Kokoro's local Python environment is missing.",
                                            interpreter);
        Folder = Path.Combine(projectRoot, "outputs/emage_sentence/.speech_sessions",
                              Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Folder);
        int parentPid;
        using (var parent = Process.GetCurrentProcess()) parentPid = parent.Id;
        var info =
            new ProcessStartInfo { FileName = interpreter,
                                   Arguments = "-u -m commu_motion.kokoro_runtime --project-root " +
                                               Quote(projectRoot) + " --session-folder " +
                                               Quote(Folder) + " --parent-pid " + parentPid,
                                   WorkingDirectory = projectRoot,
                                   UseShellExecute = false,
                                   CreateNoWindow = true,
                                   RedirectStandardOutput = true,
                                   RedirectStandardError = true };
        info.EnvironmentVariables["LANG"] = "en_US.UTF-8";
        info.EnvironmentVariables["LC_ALL"] = "en_US.UTF-8";
        process = new Process { StartInfo = info };
        process.OutputDataReceived += Output;
        process.ErrorDataReceived += Output;
        try
        {
            if (!process.Start())
                throw new InvalidOperationException("Cannot start Kokoro Puck.");
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
        }
        catch
        {
            process.Dispose();
            process = null;
            throw;
        }
        nextPoll = 0;
        Message = "Loading Kokoro Puck for the first sentence…";
    }

    public void Poll(float now)
    {
        if (process == null || now < nextPoll)
            return;
        nextPoll = now + .25f;
        Flush();
        string statusPath = Path.Combine(Folder, "status.json");
        try
        {
            if (File.Exists(statusPath))
                Message = JsonUtility.FromJson<Status>(File.ReadAllText(statusPath)).message;
            if (process.HasExited && (!File.Exists(statusPath) || Message == "Kokoro Puck ready."))
                Message = "Kokoro Puck stopped. Generate again to reload the voice.";
        }
        catch (IOException)
        {
        }
    }

    private void Output(object sender, DataReceivedEventArgs args)
    {
        if (args.Data != null)
            lines.Enqueue(args.Data);
    }

    private void Flush()
    {
        if (string.IsNullOrEmpty(Folder))
            return;
        var text = new StringBuilder();
        while (lines.TryDequeue(out string line))
            text.AppendLine(line);
        if (text.Length > 0)
            File.AppendAllText(Path.Combine(Folder, "speech_worker.log"), text.ToString());
    }

    public void Dispose()
    {
        if (process == null)
            return;
        try
        {
            File.WriteAllText(Path.Combine(Folder, "shutdown"), "stop");
            if (!process.WaitForExit(300))
                process.Kill();
            process.WaitForExit(1000);
        }
        catch (InvalidOperationException)
        {
        }
        finally
        {
            process.OutputDataReceived -= Output;
            process.ErrorDataReceived -= Output;
            process.Dispose();
            process = null;
            Flush();
            Message = "Kokoro Puck stopped.";
        }
    }

    private static string Quote(string value) =>
        "\"" + value.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
}
}
