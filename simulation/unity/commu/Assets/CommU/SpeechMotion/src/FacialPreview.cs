using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Video;

namespace CommU.SpeechMotion
{
/// <summary>Owns video preparation and GPU resources for the current clip only.</summary>
public sealed class FacialPreview : IDisposable
{
    private bool currentClipReady;
    public VideoPlayer Player { get; }
    public RenderTexture Texture { get; private set; }
    public string Error { get; private set; }
    public string OpenPath { get; private set; }
    public string BackendLabel { get; private set; }
    public bool IsReady => currentClipReady && Player && Player.isPrepared && Texture;

    public FacialPreview(GameObject owner)
    {
        Player = owner.AddComponent<VideoPlayer>();
        Player.playOnAwake = false;
        Player.audioOutputMode = VideoAudioOutputMode.None;
        Player.renderMode = VideoRenderMode.RenderTexture;
        Player.timeReference = VideoTimeReference.ExternalTime;
        Player.waitForFirstFrame = true;
        Player.skipOnDrop = true;
        Player.errorReceived += OnError;
    }

    public void Clear()
    {
        // Stop can retain native isPrepared state. Never use it as clip ownership.
        currentClipReady = false;
        Error = null;
        OpenPath = null;
        if (Player)
            Player.Stop();
    }

    public IEnumerator Prepare(string previewPath, string openPath, string backend)
    {
        Clear();
        OpenPath = openPath;
        BackendLabel = backend == "audio2face" ? "NVIDIA Audio2Face" : "EMAGE";
        ReleaseTexture();
        Texture = new RenderTexture(384, 384, 0);
        Texture.Create();
        Player.targetTexture = Texture;
        Player.url = new Uri(previewPath).AbsoluteUri;
        Player.externalReferenceTime = 0;
        Player.Prepare();
        float deadline = Time.realtimeSinceStartup + 15;
        while (!Player.isPrepared && Error == null && Time.realtimeSinceStartup < deadline)
            yield return null;
        if (!Player.isPrepared)
        {
            Error = Error ?? "Video preparation timed out.";
            yield break;
        }
        Player.time = 0;
        Player.Play();
        deadline = Time.realtimeSinceStartup + 2;
        while (Player.frame < 0 && Error == null && Time.realtimeSinceStartup < deadline)
            yield return null;
        if (Player.frame < 0 || Error != null)
        {
            Error = Error ?? "Video first-frame decoding timed out.";
            Player.Stop();
            yield break;
        }
        Player.Pause();
        Player.time = 0;
        currentClipReady = true;
    }

    public void Play(float position)
    {
        if (!IsReady)
            return;
        Seek(position);
        Player.Play();
    }

    public void Synchronize(float position)
    {
        if (IsReady)
            Player.externalReferenceTime = position;
    }

    public void Seek(float position)
    {
        if (!IsReady)
            return;
        Player.externalReferenceTime = position;
        Player.time = position;
    }

    public void Pause()
    {
        if (Player)
            Player.Pause();
    }
    private void OnError(VideoPlayer player, string message) => Error = message;

    private void ReleaseTexture()
    {
        if (!Texture)
            return;
        Texture.Release();
        UnityEngine.Object.Destroy(Texture);
        Texture = null;
    }

    public void Dispose()
    {
        Clear();
        if (Player)
            Player.errorReceived -= OnError;
        ReleaseTexture();
    }
}
}
