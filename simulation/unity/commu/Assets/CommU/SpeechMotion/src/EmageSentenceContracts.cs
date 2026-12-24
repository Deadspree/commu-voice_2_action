using System;

// Public fields are required by Unity's JsonUtility and preserve the existing wire protocol.
[Serializable]
public sealed class EmageSentenceRequest
{
    public string sentence;
    public string voice = "am_puck";
    public string speechBackend = "kokoro";
    public float speechSpeed = 1;
    public string speechSessionFolder = "";
    public string audioPath;
    public string facialBackend = "audio2face";
    public int wordsPerMinute = 150;
    public int seed = 42;
    public bool includeFace = true;
    public bool armsOnly;
    public bool excludeHeadMotion;
    public bool uprightPosture = true;
}

[Serializable]
public sealed class EmageSentenceGroup
{
    public int pid;
    public int pgid;
}

[Serializable]
public sealed class EmageSentenceStatus
{
    public string stage;
    public string message;
    public string bodyMessage;
    public string faceMessage;
}

[Serializable]
public sealed class EmageSentenceResult
{
    public string sentence;
    public string clipFile;
    public string audioFile;
    public string mocapFile;
    public string facialBackend;
    public string facePreviewFile;
    public string faceVideoFile;
    public bool armsOnly;
    public bool includeFace;
    public float generationSeconds;
}
