using System;
using System.Collections;
using System.IO;
using CommU.SpeechMotion;
using UnityEngine;
using UnityEngine.Video;

/// <summary>
/// Scene composition root. Coordinates independent generation, playback and view services.
/// Existing serialized field names and public commands are retained for scene compatibility.
/// </summary>
public class EmageSentencePlayer : MonoBehaviour
{
    public GameObject robotPrefab;
    [TextArea(2, 5)]
    public string sentence = "Hello! I am CommU. It is nice to meet you, and I am happy to show " +
                             "you how I can move while speaking.";
    public string voice = "Samantha";
    public string facialBackend = "audio2face";
    public bool useAudioFile;
    public string audioFilePath = "";
    public string pythonRelativePath = ".venv-emage/bin/python";
    public string projectRootOverride = "";
    public string exampleJob = "outputs/emage_sentence/audio2face_example_20261215";
    public bool includeFace = true;
    public bool armsOnly;
    public bool excludeHeadMotion;
    public bool uprightPosture = true;
    public int wordsPerMinute = 150;
    public string uprightDemoJob = "outputs/emage_sentence/upright_greeting_20261222";
    public string originalDemoJob = "outputs/emage_sentence/20261221T145317612Z_1f6a67da";

    private DirectIkComparison preview;
    private GenerationSession generation;
    private SynchronizedPlayback playback;
    private FacialPreview facial;
    private SentenceControlPanel panel;
    private string projectRoot;
    private string loadedFolder;
    private string status = "Enter a sentence and choose Generate & Play.";
    private string bodyMessage = "";
    private string faceMessage = "";
    private bool loading;
    private int lastWidth;
    private int lastHeight;

    public string Status => status;
    public bool Busy => IsGenerating || loading;
    public bool IsGenerating => generation != null && generation.IsRunning;
    public bool IsPreparing => playback != null && playback.IsPreparing;
    public bool IsPlaying => playback != null && playback.IsPlaying;
    public DirectIkComparison Preview => preview;
    public bool HasAudio => playback != null && playback.HasAudio;
    public float Position => playback != null ? playback.Position : 0;
    public bool HasFacialPreview => facial != null && facial.IsReady;
    public VideoPlayer FacialVideo => facial?.Player;
    public RenderTexture FacialTexture => facial?.Texture;
    public string FacialBackendLabel => facial?.BackendLabel;
    public string FacialOpenPath => facial?.OpenPath;
    public string CurrentJobFolder => generation?.JobFolder;
    public string LoadedFolder => loadedFolder;
    public string BodyMessage => bodyMessage;
    public string FaceMessage => faceMessage;
    public string OutputFolder =>
        !string.IsNullOrEmpty(CurrentJobFolder) ? CurrentJobFolder : loadedFolder;

    public void Initialize()
    {
        if (preview)
            return;
        projectRoot = string.IsNullOrEmpty(projectRootOverride)
                          ? Path.GetFullPath(Path.Combine(Application.dataPath, "../../../.."))
                          : projectRootOverride;
        preview = new GameObject("EMAGE human and CommU").AddComponent<DirectIkComparison>();
        preview.robotPrefab = robotPrefab;
        preview.externalPlayback = true;
        preview.excludeHeadMotion = excludeHeadMotion;
        preview.playing = false;
        preview.Initialize();
        preview.LoadExternalClip(
            Path.Combine(projectRoot, "emage_face_test/config/idle_reference.json"));
        gameObject.AddComponent<AudioListener>();
        generation = new GenerationSession();
        facial = new FacialPreview(gameObject);
        playback = new SynchronizedPlayback(this, preview, facial, SetMessage);
        panel = new SentenceControlPanel(this);
        ConfigureViews();
    }

    private void Start()
    {
        try
        {
            Initialize();
        }
        catch (Exception error)
        {
            status = "Setup failed: " + error.Message;
            Debug.LogException(error);
        }
    }

    public void Generate()
    {
        if (Busy)
            return;
        if (useAudioFile && !File.Exists(audioFilePath))
        {
            status = "Choose an existing WAV audio file first.";
            return;
        }
        if (!useAudioFile && string.IsNullOrWhiteSpace(sentence))
        {
            status = "Enter a sentence first.";
            return;
        }
        try
        {
            Pause();
            playback.CancelTransition();
            string interpreter = Path.IsPathRooted(pythonRelativePath)
                                     ? pythonRelativePath
                                     : Path.Combine(projectRoot, pythonRelativePath);
            generation.Start(
                projectRoot, interpreter,
                new EmageSentenceRequest {
                    sentence = sentence, voice = voice,
                    audioPath = useAudioFile ? audioFilePath : "", facialBackend = facialBackend,
                    wordsPerMinute = wordsPerMinute, includeFace = includeFace, armsOnly = armsOnly,
                    excludeHeadMotion = excludeHeadMotion, uprightPosture = uprightPosture
                });
            CopyGenerationStatus();
        }
        catch (Exception error)
        {
            status = "Generation could not start: " + error.Message;
            Debug.LogException(error);
        }
    }

    private void Update()
    {
        if (!preview)
            return;
        if (lastWidth != Screen.width || lastHeight != Screen.height)
            ConfigureViews();
        if (IsGenerating)
        {
            bool finished = generation.Poll(Time.unscaledTime, out bool succeeded);
            CopyGenerationStatus();
            if (finished)
            {
                if (succeeded)
                    StartCoroutine(LoadJob(generation.JobFolder, true));
                else
                    Debug.LogError(status + " " + generation.JobFolder);
            }
        }
        playback.Tick();
    }

    private void CopyGenerationStatus()
    {
        status = generation.Message;
        bodyMessage = generation.BodyMessage;
        faceMessage = generation.FaceMessage;
    }

    private void ConfigureViews()
    {
        lastWidth = Screen.width;
        lastHeight = Screen.height;
        preview.SetViewport(
            new SentencePanelLayout(lastWidth, lastHeight).CameraViewport(HasFacialPreview));
    }

    public IEnumerator LoadJob(string folder, bool autoplay)
    {
        loading = true;
        Pause();
        playback.CancelTransition();
        facial.Clear();
        panel.Reset();
        ConfigureViews();
        status = "Motion workers are ready. Loading speech, motion and facial preview…";
        EmageSentenceResult result;
        try
        {
            result = JsonUtility.FromJson<EmageSentenceResult>(
                File.ReadAllText(Path.Combine(folder, "result.json")));
            var held = (float[])preview.RobotRig.controller.JointAngles.Clone();
            preview.LoadExternalClip(Path.Combine(folder, result.clipFile));
            preview.RobotRig.controller.ApplyExternalPose(held);
        }
        catch (Exception error)
        {
            loading = false;
            status = "Cannot load generated motion: " + error.Message;
            yield break;
        }
        yield return playback.LoadAudio(Path.Combine(folder, result.audioFile));
        if (playback.Error != null)
        {
            loading = false;
            status = playback.Error;
            yield break;
        }
        bodyMessage = "Body motion: ready.";
        faceMessage = result.includeFace ? "Facial motion: ready." : "Facial motion disabled.";
        string previewPath = Path.Combine(folder, string.IsNullOrEmpty(result.facePreviewFile)
                                                      ? (result.facialBackend == "audio2face"
                                                             ? "audio2face/face_silent.mp4"
                                                             : "face_silent.mp4")
                                                      : result.facePreviewFile);
        string openPath =
            Path.Combine(folder, string.IsNullOrEmpty(result.faceVideoFile)
                                     ? (result.facialBackend == "audio2face" ? "audio2face/face.mp4"
                                                                             : "face.mp4")
                                     : result.faceVideoFile);
        if (result.includeFace && File.Exists(previewPath))
            yield return facial.Prepare(previewPath, openPath, result.facialBackend);
        ConfigureViews();
        // Publish ownership only after every enabled media asset has prepared.
        loadedFolder = folder;
        loading = false;
        status = facial.Error == null ? "Ready. Speech, robot motion and facial output loaded."
                                      : "Robot motion ready. Facial preview error: " + facial.Error;
        if (autoplay)
            Replay();
    }

    public void SetExcludeHeadMotion(bool excluded)
    {
        excludeHeadMotion = excluded;
        if (!preview)
            return;
        preview.excludeHeadMotion = excluded;
        if (preview.Clip == null)
            return;
        var pose = (float[])preview.RobotRig.controller.JointAngles.Clone();
        int frame = Mathf.Clamp(Mathf.RoundToInt(Position * preview.Clip.hz), 0,
                                preview.Clip.frames.Length - 1);
        for (int joint = 6; joint < 9; joint++)
            pose[joint] =
                excluded || preview.armsOnly ? 0 : preview.Clip.frames[frame].angles[joint];
        preview.RobotRig.controller.ApplyExternalPose(pose);
    }

    public void LoadExample() => LoadSavedExample(exampleJob, false);
    public void LoadPostureDemo(string relativePath) => LoadSavedExample(relativePath, true);

    private void LoadSavedExample(string relativePath, bool autoplay)
    {
        string folder = Path.Combine(projectRoot, relativePath);
        if (File.Exists(Path.Combine(folder, "result.json")))
            StartCoroutine(LoadJob(folder, autoplay));
        else
            status = "Example files are missing. Generate a sentence first.";
    }

    public void SetMessage(string message) => status = message;
    public void Replay()
    {
        if (HasAudio && !Busy)
            playback.Replay();
    }
    public void Play()
    {
        if (HasAudio && !Busy)
            playback.Play();
    }
    public void Pause() => playback?.Pause();
    public void Seek(float time) => playback.Seek(time);

    public void CancelGeneration()
    {
        if (generation != null && generation.Cancel())
            status = generation.Message;
    }

    private void OnGUI() => panel?.Draw();

    private void OnDestroy()
    {
        generation?.Dispose();
        playback?.Dispose();
        facial?.Dispose();
    }
}
