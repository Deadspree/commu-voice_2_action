using System;
using UnityEngine;

namespace CommU.SpeechMotion
{
/// <summary>Draws controls only; generation, playback and resource ownership stay in
/// services.</summary>
public sealed class SentenceControlPanel
{
    private readonly EmageSentencePlayer owner;
    private bool enlargeFace;
    private GUISkin styledSkin;
    private GUIStyle text, title, button, check, input, toolbar, slider, thumb;
    private SentencePanelLayout Layout => new SentencePanelLayout(Screen.width, Screen.height);
    private float InterfaceScale => Layout.Scale;
    private float InterfaceWidth => Layout.Width;
    private float ControlsHeight => Layout.ControlsHeight;
    private float FooterHeight => Layout.FooterHeight;
    private bool WideControls => Layout.WideControls;
    private bool WrapOptions => Layout.WrapOptions;

    public SentenceControlPanel(EmageSentencePlayer owner)
    {
        this.owner = owner;
    }
    public void Reset()
    {
        enlargeFace = false;
    }
    private void EnsureStyles()
    {
        if (styledSkin == GUI.skin && text != null)
            return;
        styledSkin = GUI.skin;
        text = ReadableStyle(GUI.skin.label);
        text.wordWrap = true;
        text.alignment = TextAnchor.MiddleLeft;
        title = ReadableStyle(text, 24);
        title.fontStyle = FontStyle.Bold;
        button = ReadableStyle(GUI.skin.button);
        button.wordWrap = true;
        check = ReadableStyle(button, 22);
        check.fontStyle = FontStyle.Bold;
        check.alignment = TextAnchor.MiddleCenter;
        check.padding = new RectOffset(0, 0, 0, 0);
        input = ReadableStyle(GUI.skin.textArea, 20);
        input.padding = new RectOffset(12, 12, 8, 8);
        toolbar = ReadableStyle(GUI.skin.button);
        toolbar.fontStyle = FontStyle.Bold;
        slider = new GUIStyle(GUI.skin.horizontalSlider) { fixedHeight = 12 };
        thumb = new GUIStyle(GUI.skin.horizontalSliderThumb) { fixedWidth = 26, fixedHeight = 26 };
    }
    static GUIStyle ReadableStyle(GUIStyle source, int size = 18)
    {
        var style = new GUIStyle(source) { fontSize = size };
        var ink = new Color(.08f, .12f, .18f);
        style.normal.textColor = style.hover.textColor = style.active.textColor =
            style.focused.textColor = ink;
        style.onNormal.textColor = style.onHover.textColor = style.onActive.textColor =
            style.onFocused.textColor = ink;
        return style;
    }
    bool LargeToggle(Rect rect, bool value, string label, GUIStyle text, GUIStyle button)
    {
        if (GUI.Button(rect, GUIContent.none, GUIStyle.none))
            value = !value;
        var square = new Rect(rect.x, rect.y + 8, 28, 28);
        GUI.Box(square, value ? "✓" : "", button);
        GUI.Label(new Rect(rect.x + 38, rect.y, rect.width - 38, rect.height), label, text);
        return value;
    }
    public void Draw()
    {
        var previousMatrix = GUI.matrix;
        var previousColor = GUI.color;
        bool previousEnabled = GUI.enabled;
        GUI.matrix = Matrix4x4.Scale(Vector3.one * InterfaceScale);
        try
        {
            DrawInterface();
        }
        finally
        {
            GUI.enabled = previousEnabled;
            GUI.color = previousColor;
            GUI.matrix = previousMatrix;
        }
    }
    void DrawInterface()
    {
        float width = InterfaceWidth, height = Screen.height / InterfaceScale;
        GUI.color = new Color(.95f, .96f, .98f);
        GUI.DrawTexture(new Rect(0, 0, width, ControlsHeight + 48), Texture2D.whiteTexture);
        GUI.DrawTexture(new Rect(0, height - FooterHeight, width, FooterHeight),
                        Texture2D.whiteTexture);
        GUI.color = Color.white;
        EnsureStyles();
        GUI.Label(new Rect(20, 10, width - 330, 36),
                  width < 900 ? "Speech → CommU" : "Speech → animated CommU", title);
        GUI.enabled = !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy;
        owner.useAudioFile =
            GUI.Toolbar(new Rect(width - 300, 10, 280, 40), owner.useAudioFile ? 1 : 0,
                        new[] { "Sentence", "WAV file" }, toolbar) == 1;
        if (owner.useAudioFile)
        {
            owner.audioFilePath =
                GUI.TextField(new Rect(20, 60, width - 220, 44), owner.audioFilePath, input);
            if (GUI.Button(new Rect(width - 188, 60, 168, 44), "Choose WAV", button))
            {
#if UNITY_EDITOR
                string selected =
                    UnityEditor.EditorUtility.OpenFilePanel("Choose speech audio", "", "wav");
                if (!string.IsNullOrEmpty(selected))
                    owner.audioFilePath = selected;
#else
                owner.SetMessage("Paste the full path to a WAV file.");
#endif
            }
            GUI.Label(new Rect(20, 106, width - 40, 30),
                      "One recording drives body motion and speech playback.", text);
        }
        else
            owner.sentence =
                GUI.TextArea(new Rect(20, 60, width - 40, 68), owner.sentence, 1000, input);
        if (GUI.Button(new Rect(20, 140, 210, 44), "Generate & Play", button))
            owner.Generate();
        float optionsY = WideControls ? 140 : 196, optionsX = WideControls ? 250 : 20;
        owner.armsOnly = LargeToggle(new Rect(optionsX, optionsY, 150, 44), owner.armsOnly,
                                     "Arms only", text, check);
        bool excluded = LargeToggle(new Rect(optionsX + 162, optionsY, 225, 44),
                                    owner.excludeHeadMotion, "Exclude head motion", text, check);
        if (excluded != owner.excludeHeadMotion)
            owner.SetExcludeHeadMotion(excluded);
        GUI.enabled = GUI.enabled && !owner.HardwareEnabled;
        owner.includeFace = LargeToggle(new Rect(WrapOptions ? 20 : optionsX + 399,
                                                 WrapOptions ? optionsY + 56 : optionsY, 170, 44),
                                        owner.includeFace, "Facial motion", text, check);
        GUI.enabled = !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy;
        float settingsY = WideControls ? 196 : WrapOptions ? 308 : 252;
        GUI.Label(new Rect(20, settingsY, 180, 44),
                  owner.useAudioFile ? "Recorded audio"
                  : owner.speechBackend == "kokoro"
                      ? "Puck: " + owner.speechSpeed.ToString("F2") + "×"
                      : "Speech: " + owner.wordsPerMinute + " wpm",
                  text);
        GUI.enabled =
            !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy && !owner.useAudioFile;
        float sliderWidth = WideControls ? 170 : Mathf.Max(65, width - 425);
        if (owner.speechBackend == "kokoro")
            owner.speechSpeed =
                Mathf.Round(GUI.HorizontalSlider(new Rect(205, settingsY + 16, sliderWidth, 28),
                                                 owner.speechSpeed, .7f, 1.5f, slider, thumb) *
                            100) /
                100;
        else
            owner.wordsPerMinute = Mathf.RoundToInt(
                GUI.HorizontalSlider(new Rect(205, settingsY + 16, sliderWidth, 28),
                                     owner.wordsPerMinute, 100, 220, slider, thumb));
        GUI.enabled = !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy;
        if (GUI.Button(new Rect(WideControls ? 400 : width - 200, settingsY, 180, 44),
                       "Load example", button))
        {
            owner.LoadExample();
        }
        GUI.enabled = !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy &&
                      owner.includeFace && !owner.HardwareEnabled;
        owner.facialBackend =
            GUI.Toolbar(new Rect(WideControls ? 600 : 20, WideControls ? settingsY : settingsY + 56,
                                 280, 44),
                        owner.facialBackend == "audio2face" ? 0 : 1,
                        new[] { "Audio2Face", "EMAGE" }, toolbar) == 0
                ? "audio2face"
                : "emage";
        GUI.enabled = !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy;
        float volumeY = ControlsHeight - 278;
        GUI.enabled = !owner.IsPlaying && !owner.IsPreparing && !owner.HardwareBusy;
        GUI.Label(new Rect(20, volumeY, 180, 44),
                  "Robot volume: " + Mathf.RoundToInt(owner.RobotVolume * 100) + "%", text);
        float volume =
            Mathf.Round(GUI.HorizontalSlider(new Rect(205, volumeY + 16, sliderWidth, 28),
                                             owner.RobotVolume, 0, 1, slider, thumb) *
                        100) /
            100;
        if (Mathf.Abs(volume - owner.RobotVolume) > .001f)
            owner.SetRobotVolume(volume);
        GUI.Label(new Rect(230 + sliderWidth, volumeY,
                           Mathf.Max(0, Mathf.Min(150, width - sliderWidth - 250)), 44),
                  "Next playback", text);
        float hardwareY = ControlsHeight - 222;
        GUI.enabled = owner.HardwareEnabled || (!owner.Busy && !owner.IsPlaying &&
                                                !owner.IsPreparing && !owner.HardwareBusy);
        if (GUI.Button(new Rect(20, hardwareY, 235, 44),
                       owner.HardwareEnabled ? "Disable robot output" : "Enable robot output",
                       button))
            owner.SetHardwareEnabled(!owner.HardwareEnabled);
        GUI.enabled = true;
        GUI.Label(new Rect(270, hardwareY, width - 290, 44), owner.HardwareStatus, text);
        GUI.enabled = !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy;
        float postureY = ControlsHeight - 166;
        owner.uprightPosture = LargeToggle(new Rect(20, postureY, 235, 44), owner.uprightPosture,
                                           "Upright posture", text, check);
        float demoWidth = Mathf.Min(160, (width - 302) / 2);
        if (GUI.Button(new Rect(270, postureY, demoWidth, 44), "Upright demo", button))
        {
            owner.uprightPosture = true;
            owner.LoadPostureDemo(owner.uprightDemoJob);
        }
        if (GUI.Button(new Rect(282 + demoWidth, postureY, demoWidth, 44), "Original demo", button))
        {
            owner.uprightPosture = false;
            owner.LoadPostureDemo(owner.originalDemoJob);
        }
        GUI.enabled = true;
        float statusY = ControlsHeight - 110;
        if (owner.IsGenerating &&
            GUI.Button(new Rect(width - 140, statusY, 120, 44), "Cancel", button))
            owner.CancelGeneration();
        GUI.Label(new Rect(20, statusY, width - (owner.IsGenerating ? 180 : 40), 44), owner.Status,
                  text);
        GUI.Label(new Rect(20, statusY + 46, width - 40, 28), owner.BodyMessage, text);
        GUI.Label(new Rect(20, statusY + 76, width - 40, 28),
                  owner.includeFace ? owner.FaceMessage : owner.SpeechStatus, text);
        float columns = owner.HasFacialPreview ? 3 : 2;
        GUI.Label(new Rect(16, ControlsHeight + 4, width / columns - 32, 44),
                  "EMAGE body · front / side", text);
        GUI.Label(new Rect(width / columns + 16, ControlsHeight + 4, width / columns - 32, 44),
                  "CommU · front / side", text);
        if (owner.HasFacialPreview)
            DrawFacialPreview(text, button, width, height);
        GUI.enabled = owner.HasAudio && !owner.Busy &&
                      (owner.IsPlaying || owner.IsPreparing || !owner.HardwareBusy);
        float y = height - FooterHeight + 16;
        if (GUI.Button(new Rect(20, y, 110, 44),
                       owner.IsPlaying || owner.IsPreparing ? "Pause" : "Play", button))
        {
            if (owner.IsPlaying || owner.IsPreparing)
                owner.Pause();
            else if (owner.Position <= 0 || owner.Position >= owner.Preview.Duration)
                owner.Replay();
            else
                owner.Play();
        }
        GUI.enabled = owner.HasAudio && !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy;
        if (GUI.Button(new Rect(142, y, 110, 44), "Replay", button))
            owner.Replay();
        string folder = owner.OutputFolder;
        GUI.enabled = !string.IsNullOrEmpty(folder);
        if (GUI.Button(new Rect(264, y, 200, 44), "Open output folder", button))
            Application.OpenURL(new Uri(folder).AbsoluteUri);
        GUI.enabled = owner.HasAudio && !owner.Busy && !owner.IsPreparing && !owner.HardwareBusy;
        float seekX = width >= 900 ? 490 : 20, seekY = width >= 900 ? y + 16 : y + 68;
        float seek = GUI.HorizontalSlider(
            new Rect(seekX, seekY, Mathf.Max(50, width - seekX - 175), 28), owner.Position, 0,
            owner.Preview ? owner.Preview.Duration : 0, slider, thumb);
        if (owner.Preview && owner.HasAudio && Mathf.Abs(seek - owner.Position) > .001f)
            owner.Seek(seek);
        GUI.enabled = true;
        GUI.Label(new Rect(width - 155, seekY - 12, 140, 40),
                  owner.Position.ToString("F1") + " / " +
                      (owner.Preview ? owner.Preview.Duration : 0).ToString("F1") + " s",
                  text);
        if (enlargeFace && owner.HasFacialPreview)
        {
            GUI.color = new Color(.94f, .95f, .97f);
            GUI.DrawTexture(new Rect(0, 0, width, height), Texture2D.whiteTexture);
            GUI.color = Color.white;
            float side = Mathf.Min(width - 40, height - 100);
            GUI.DrawTexture(new Rect((width - side) / 2, 80, side, side), owner.FacialTexture,
                            ScaleMode.ScaleToFit);
            GUI.Label(new Rect(20, 12, width - 160, 60),
                      owner.FacialBackendLabel + " output · synchronized with robot and audio",
                      text);
            if (GUI.Button(new Rect(width - 130, 16, 110, 44), "Back", button))
                enlargeFace = false;
        }
    }
    void DrawFacialPreview(GUIStyle text, GUIStyle button, float screenWidth, float screenHeight)
    {
        float left = screenWidth * 2f / 3f, width = screenWidth / 3f,
              height = screenHeight - ControlsHeight - FooterHeight;
        GUI.color = new Color(.94f, .95f, .97f);
        GUI.DrawTexture(new Rect(left, ControlsHeight, width, height), Texture2D.whiteTexture);
        GUI.color = Color.white;
        GUI.Label(new Rect(left + 12, ControlsHeight + 4, width - 24, 52),
                  owner.FacialBackendLabel + " output", text);
        float side = Mathf.Max(40, Mathf.Min(width - 24, height - 176));
        GUI.DrawTexture(new Rect(left + 12, ControlsHeight + 60, width - 24, side),
                        owner.FacialTexture, ScaleMode.ScaleToFit);
        if (GUI.Button(new Rect(left + 12, ControlsHeight + 72 + side, width - 24, 44),
                       "Enlarge face", button))
            enlargeFace = true;
        if (GUI.Button(new Rect(left + 12, ControlsHeight + 124 + side, width - 24, 44),
                       "Open face video", button))
            Application.OpenURL(new Uri(owner.FacialOpenPath).AbsoluteUri);
    }
}
}
