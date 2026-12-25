using UnityEngine;

namespace CommU.SpeechMotion
{
/// <summary>One shared geometry calculation for controls and camera viewports.</summary>
public readonly struct SentencePanelLayout
{
    public float Scale { get; }
    public float Width { get; }
    public float Height { get; }
    public bool WideControls => Width >= 1000;
    public bool WrapOptions => Width < 610;
    public float ControlsHeight => (WideControls ? 362 : WrapOptions ? 530 : 474) + 168;
    public float FooterHeight => Width >= 900 ? 96 : 134;

    public SentencePanelLayout(int screenWidth, int screenHeight)
    {
        Scale = Mathf.Clamp(Mathf.Min(screenWidth / 1200f, screenHeight / 850f), 1f, 1.5f);
        Width = screenWidth / Scale;
        Height = screenHeight / Scale;
    }

    public Rect CameraViewport(bool withFace)
    {
        float height = Mathf.Max(1, (Height - ControlsHeight - FooterHeight - 48) * Scale);
        return new Rect(0, FooterHeight / Height, withFace ? 2f / 3f : 1,
                        height / (Height * Scale));
    }
}
}
