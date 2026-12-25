// Copied into an isolated Unity project by scripts/validate_framework_unity.py.
using System;
using System.Diagnostics;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

[Serializable]
public class FrameworkWorkerPids
{
    public int body;
    public int face;
}

[Serializable]
public sealed class FrameworkSpeechInfo
{
    public string backend;
    public string voice;
    public string execution;
    public int workerPid;
    public int sampleRate;
    public float speed;
}

public static class FrameworkPlaybackValidation
{
    private static int stage;
    private static double began;
    private static double phase;
    private static string previousFolder;
    private static float heldPosition;
    private static string earlyCancellationFolder;
    private static FrameworkWorkerPids cancelledPids;
    private static int speechPid;
    private static string Root => SessionState.GetString("CommU.Framework.Root", "");
    private static string Artifact(string name) =>
        Path.Combine(Root, "outputs/emage_sentence/framework_refactor_validation_20261222", name);

    public static void Run()
    {
        string root = Environment.GetEnvironmentVariable("COMMU_VALIDATION_ROOT");
        SessionState.SetString("CommU.Framework.Root", root);
        Directory.CreateDirectory(Path.GetDirectoryName(Artifact("result.txt")));
        try
        {
            foreach (string guid in AssetDatabase.FindAssets(
                         "t:Scene", new[] { "Assets/Scenes", "Assets/_Recovery" }))
            {
                string scenePath = AssetDatabase.GUIDToAssetPath(guid);
                var scene = EditorSceneManager.OpenScene(scenePath, OpenSceneMode.Single);
                foreach (var sceneRoot in scene.GetRootGameObjects())
                    foreach (var transform in sceneRoot.GetComponentsInChildren<Transform>(true))
                        if (GameObjectUtility.GetMonoBehavioursWithMissingScriptCount(
                                transform.gameObject) != 0)
                            throw new Exception("Missing script in retained scene " + scenePath +
                                                ": " + transform.name);
            }
            var player = EmageSentenceSetup.Build();
            player.projectRootOverride = root;
            player.armsOnly = false;
            player.includeFace = false;
            EditorApplication.ExecuteMenuItem("Window/General/Game");
            SessionState.SetBool("CommU.Framework.Check", true);
            EditorApplication.isPlaying = true;
        }
        catch (Exception error)
        {
            File.WriteAllText(Artifact("result.txt"), error.ToString());
            UnityEngine.Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    [InitializeOnLoadMethod]
    private static void Register() => EditorApplication.update += Tick;

    private static void Tick()
    {
        if (!SessionState.GetBool("CommU.Framework.Check", false) || !EditorApplication.isPlaying ||
            EditorApplication.isCompiling)
            return;
        try
        {
            if (began == 0)
                began = EditorApplication.timeSinceStartup;
            if (EditorApplication.timeSinceStartup - began > 300)
            {
                var stalled = UnityEngine.Object.FindFirstObjectByType<EmageSentencePlayer>();
                throw new Exception(
                    "Framework validation timeout at stage " + stage +
                    "; status=" + stalled?.Status + "; position=" + stalled?.Position +
                    "; playing=" + stalled?.IsPlaying + "; preparing=" + stalled?.IsPreparing);
            }
            if (stage == 16)
            {
                if (Running(speechPid))
                {
                    if (EditorApplication.timeSinceStartup - phase > 3)
                        throw new Exception("Kokoro worker survived scene teardown.");
                    return;
                }
                SessionState.SetBool("CommU.Framework.Check", false);
                File.WriteAllText(
                    Artifact("result.txt"),
                    "FRAMEWORK_UNITY_OK: retained scenes, legacy WAV/facial jobs, parallel generation, DSP playback, seeking and cancellation; new Puck text-to-body generation, 16kHz audio, voice/speed provenance, resident model reuse, cancelled-job isolation and speech-worker teardown.");
                UnityEngine.Debug.Log(File.ReadAllText(Artifact("result.txt")));
                EditorApplication.Exit(0);
                return;
            }
            var player = UnityEngine.Object.FindFirstObjectByType<EmageSentencePlayer>();
            if (!player || !player.Preview)
                return;
            if (stage == 0)
            {
                Application.runInBackground = true;
                player.StartCoroutine(
                    player.LoadJob(Path.Combine(Root, player.uprightDemoJob), false));
                stage = 1;
                return;
            }
            if (stage == 1)
            {
                if (player.Busy)
                    return;
                if (!player.HasAudio || player.HasFacialPreview)
                    throw new Exception("Body-only demo state invalid");
                player.StartCoroutine(player.LoadJob(
                    Path.Combine(Root, "outputs/emage_sentence/audio2face_example_20261215"),
                    false));
                stage = 2;
                return;
            }
            if (stage == 2)
            {
                if (player.Busy)
                    return;
                if (!player.HasFacialPreview)
                    throw new Exception("Old NVIDIA example no longer loads");
                player.Replay();
                stage = 3;
                return;
            }
            if (stage == 3)
            {
                if (player.Position < 1)
                    return;
                CheckVideo(player);
                previousFolder = player.LoadedFolder;
                player.useAudioFile = true;
                player.audioFilePath = Path.Combine(
                    Root, "outputs/emage_sentence/audio2face_example_20261215/speech_raw.wav");
                player.includeFace = true;
                player.facialBackend = "audio2face";
                player.armsOnly = true;
                player.uprightPosture = true;
                player.Generate();
                heldPosition = player.Position;
                stage = 4;
                return;
            }
            if (stage == 4)
            {
                if (player.Busy)
                {
                    if (player.LoadedFolder != previousFolder)
                        throw new Exception("Partial worker result was published");
                    if (!File.Exists(Path.Combine(player.CurrentJobFolder, "result.json")) &&
                        Mathf.Abs(player.Position - heldPosition) > .001f)
                        throw new Exception("Playback advanced while waiting for workers");
                    return;
                }
                if (player.LoadedFolder == previousFolder)
                    throw new Exception("New generation failed: " + player.Status);
                File.WriteAllText(Artifact("generated_job.txt"), player.LoadedFolder);
                stage = 5;
                return;
            }
            if (stage == 5)
            {
                if (player.Position < 1)
                    return;
                CheckVideo(player);
                foreach (int joint in new[] { 0, 1, 6, 7, 8 })
                    if (Mathf.Abs(player.Preview.RobotRig.controller.JointAngles[joint]) > 1e-4)
                        throw new Exception("Arms-only changed torso/head");
                player.Seek(.5f);
                phase = EditorApplication.timeSinceStartup;
                stage = 6;
                return;
            }
            if (stage == 6)
            {
                if (Math.Abs(player.FacialVideo.time - .5) > .08)
                {
                    if (EditorApplication.timeSinceStartup - phase > 3)
                        throw new Exception("Facial seek no longer works");
                    return;
                }
                ScreenCapture.CaptureScreenshot(Artifact("parallel_arms_face.png"));
                phase = EditorApplication.timeSinceStartup;
                stage = 7;
                return;
            }
            if (stage == 7)
            {
                if (EditorApplication.timeSinceStartup - phase < .5)
                    return;
                player.StartCoroutine(
                    player.LoadJob(Path.Combine(Root, player.uprightDemoJob), false));
                stage = 8;
                return;
            }
            if (stage == 8)
            {
                if (player.Busy)
                    return;
                if (player.HasFacialPreview)
                    throw new Exception("Stale face panel covers body-only playback");
                foreach (var camera in UnityEngine.Object.FindObjectsByType<Camera>(
                             FindObjectsSortMode.None))
                    if (camera.name.EndsWith(" robot") && Mathf.Abs(camera.rect.x - .5f) > .001f)
                        throw new Exception("Body-only camera layout is wrong");
                player.Generate();
                earlyCancellationFolder = player.CurrentJobFolder;
                player.CancelGeneration();
                phase = EditorApplication.timeSinceStartup;
                stage = 81;
                return;
            }
            if (stage == 81)
            {
                if (EditorApplication.timeSinceStartup - phase < .5)
                    return;
                if (player.Busy ||
                    File.Exists(Path.Combine(earlyCancellationFolder, "worker_processes.json")))
                    throw new Exception("Immediate cancellation allowed workers to start");
                player.Generate();
                phase = EditorApplication.timeSinceStartup;
                stage = 9;
                return;
            }
            if (stage == 9)
            {
                string path = Path.Combine(player.CurrentJobFolder, "worker_processes.json");
                if (!File.Exists(path))
                {
                    if (EditorApplication.timeSinceStartup - phase > 10)
                        throw new Exception("Cancellation workers did not start");
                    return;
                }
                cancelledPids = JsonUtility.FromJson<FrameworkWorkerPids>(File.ReadAllText(path));
                player.CancelGeneration();
                phase = EditorApplication.timeSinceStartup;
                stage = 10;
                return;
            }
            if (stage == 10)
            {
                if (Running(cancelledPids.body) || Running(cancelledPids.face))
                {
                    if (EditorApplication.timeSinceStartup - phase > 3)
                        throw new Exception("Workers survived cancellation");
                    return;
                }
                player.useAudioFile = false;
                player.includeFace = false;
                player.armsOnly = false;
                player.speechBackend = "kokoro";
                // An older scene may retain its serialized Samantha field.
                player.voice = "Samantha";
                player.speechSpeed = 1;
                player.sentence = "Hello! I am CommU. It is nice to meet you.";
                previousFolder = player.LoadedFolder;
                player.Generate();
                stage = 11;
                return;
            }
            if (stage == 11 || stage == 13)
            {
                if (player.Busy)
                    return;
                if (player.LoadedFolder == previousFolder)
                    throw new Exception("Puck generation failed: " + player.Status);
                var speech = JsonUtility.FromJson<FrameworkSpeechInfo>(
                    File.ReadAllText(Path.Combine(player.LoadedFolder, "speech_synthesis.json")));
                if (speech.backend != "kokoro" || speech.voice != "am_puck" ||
                    speech.execution != "resident" || speech.sampleRate != 16000 ||
                    speech.workerPid <= 0 || !player.HasAudio || player.HasFacialPreview)
                    throw new Exception("Puck speech provenance or loaded media is incorrect.");
                if (stage == 11)
                {
                    speechPid = speech.workerPid;
                    File.WriteAllText(Artifact("kokoro_job.txt"), player.LoadedFolder);
                    stage = 12;
                }
                else
                {
                    if (speech.workerPid != speechPid || Mathf.Abs(speech.speed - 1.15f) > .001f)
                        throw new Exception("Puck model was reloaded or speed was not applied.");
                    stage = 14;
                }
                return;
            }
            if (stage == 12)
            {
                if (player.Position < .5f)
                    return;
                player.sentence = "I am happy to speak with you using my new voice.";
                player.speechSpeed = 1.15f;
                previousFolder = player.LoadedFolder;
                player.Generate();
                stage = 13;
                return;
            }
            if (stage == 14)
            {
                if (player.Position < .5f)
                    return;
                player.Generate();
                player.CancelGeneration();
                phase = EditorApplication.timeSinceStartup;
                stage = 15;
                return;
            }
            if (stage == 15)
            {
                if (EditorApplication.timeSinceStartup - phase < .5f)
                    return;
                if (player.Busy || !Running(speechPid))
                    throw new Exception("Job cancellation stopped the resident Puck worker.");
                UnityEngine.Object.Destroy(player.gameObject);
                phase = EditorApplication.timeSinceStartup;
                stage = 16;
            }
        }
        catch (Exception error)
        {
            SessionState.SetBool("CommU.Framework.Check", false);
            File.WriteAllText(Artifact("result.txt"), error.ToString());
            UnityEngine.Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    private static void CheckVideo(EmageSentencePlayer player)
    {
        if (!player.HasFacialPreview || player.FacialVideo.frame < 10 ||
            Math.Abs(player.FacialVideo.time - player.Position) > .2)
            throw new Exception("Audio/video/robot clocks disagree");
    }

    private static bool Running(int pid)
    {
        try
        {
            using (var process = Process.GetProcessById(pid)) return !process.HasExited;
        }
        catch (ArgumentException)
        {
            return false;
        }
    }
}
