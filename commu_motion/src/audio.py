"""Audio input adapters and deterministic alignment with the motion timeline."""

import math
import shutil
from pathlib import Path
from typing import Protocol

import numpy as np

from .configuration import MotionSettings, RuntimePaths
from .contracts import AudioTiming, FloatArray, MotionRequest, PreparedAudio
from .storage import JobProgress, JobStore, ToolRunner


class SpeechSynthesizer(Protocol):
    def synthesize(self, request: MotionRequest, store: JobStore) -> None: ...


class MacOsSpeechSynthesizer:
    """Use the same installed macOS voice and PCM conversion as the Unity workflow."""

    def __init__(self, tools: ToolRunner):
        self.tools = tools

    def synthesize(self, request: MotionRequest, store: JobStore) -> None:
        self.tools.run(
            [
                "/usr/bin/say",
                "-v",
                request.voice,
                "-r",
                str(request.words_per_minute),
                "-f",
                store.path("sentence.txt"),
                "-o",
                store.path("speech.aiff"),
            ],
            store,
        )
        self.tools.run(
            [
                "/usr/bin/afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                store.path("speech.aiff"),
                store.path("speech_raw.wav"),
            ],
            store,
        )


class LocalSpeechSynthesizer:
    """Select the requested local voice without substituting a different engine."""

    def __init__(self, paths: RuntimePaths, tools: ToolRunner):
        self.paths = paths
        self.tools = tools

    def synthesize(self, request: MotionRequest, store: JobStore) -> None:
        if request.speech_backend == "kokoro":
            from .kokoro import KokoroSpeechSynthesizer

            KokoroSpeechSynthesizer(self.paths, self.tools).synthesize(request, store)
        elif request.speech_backend == "macos":
            MacOsSpeechSynthesizer(self.tools).synthesize(request, store)
            store.write_json(
                "speech_synthesis.json",
                dict(
                    backend="macos",
                    voice=request.voice,
                    wordsPerMinute=request.words_per_minute,
                ),
            )
        else:
            raise ValueError("Unknown speech engine.")


class AudioPreprocessor:
    """Preserve speech samples and pad silence to the 30 Hz and EMAGE window grids."""

    def __init__(self, settings: MotionSettings | None = None):
        self.settings = settings or MotionSettings()

    def prepare(self, audio: FloatArray, sample_rate: int = 16000) -> PreparedAudio:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or len(audio) == 0 or not np.isfinite(audio).all():
            raise ValueError("Speech audio must contain finite mono samples.")
        original_seconds = len(audio) / sample_rate
        cfg = self.settings
        if original_seconds > cfg.maximum_audio_seconds:
            raise ValueError(
                "This preview supports up to 60 seconds of speech; shorten the sentence."
            )
        duration_frames = max(
            cfg.minimum_audio_seconds * cfg.fps, math.ceil(len(audio) * cfg.fps / sample_rate)
        )
        playback_samples = math.ceil(duration_frames * sample_rate / cfg.fps)
        playback = np.pad(audio, (0, playback_samples - len(audio)))
        output_frames = duration_frames + 1
        # Four seed frames plus complete 60-frame inference rounds avoid remainder bugs.
        stride = cfg.inference_window_frames - cfg.seed_frames
        rounds = math.ceil(output_frames / stride)
        inference_frames = rounds * stride + cfg.seed_frames
        inference_samples = math.ceil(inference_frames * sample_rate / cfg.fps)
        inference = np.pad(playback, (0, inference_samples - len(playback)))
        timing = AudioTiming(
            original_seconds,
            duration_frames / cfg.fps,
            output_frames,
            inference_frames,
            (len(playback) - len(audio)) / sample_rate,
        )
        return PreparedAudio(playback, inference, timing)


class SpeechAudioService:
    """Prepare either TTS or a recorded WAV, then save the common worker inputs."""

    def __init__(
        self, synthesizer: SpeechSynthesizer, preprocessor: AudioPreprocessor | None = None
    ):
        self.synthesizer = synthesizer
        self.preprocessor = preprocessor or AudioPreprocessor()

    def prepare(
        self, request: MotionRequest, store: JobStore, progress: JobProgress
    ) -> PreparedAudio:
        import soundfile as sf
        from scipy.signal import resample_poly

        store.path("sentence.txt").write_text(request.sentence, encoding="utf-8")
        if request.audio_path:
            progress.overall("speech", "Preparing the selected audio recording…")
            source = Path(request.audio_path)
            shutil.copyfile(source, store.path("source_audio.wav"))
            audio, sample_rate = sf.read(source, dtype="float32")
            if audio.ndim == 2:
                audio = audio.mean(-1)
            if sample_rate != 16000:
                divisor = math.gcd(sample_rate, 16000)
                audio = resample_poly(audio, 16000 // divisor, sample_rate // divisor).astype(
                    np.float32
                )
                sample_rate = 16000
            sf.write(store.path("speech_raw.wav"), audio, sample_rate, subtype="PCM_16")
        else:
            progress.overall(
                "speech",
                "Creating speech with Kokoro Puck…"
                if request.speech_backend == "kokoro"
                else "Creating speech on this Mac…",
            )
            self.synthesizer.synthesize(request, store)
            audio, sample_rate = sf.read(store.path("speech_raw.wav"), dtype="float32")
        if sample_rate != 16000:
            raise ValueError("Speech sample rate is not 16 kHz.")
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Speech generation returned invalid or empty mono audio.")
        prepared = self.preprocessor.prepare(audio, sample_rate)
        sf.write(store.path("speech.wav"), prepared.playback, sample_rate, subtype="PCM_16")
        np.save(store.path("inference_audio.npy"), prepared.inference)
        store.write_json("worker_input.json", dict(timing=prepared.timing.to_mapping()))
        return prepared
