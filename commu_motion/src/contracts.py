"""Validated request and data objects shared by pipeline components."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating[Any]]
JsonObject = dict[str, Any]


@dataclass(frozen=True)
class MotionRequest:
    sentence: str = ""
    audio_path: str = ""
    voice: str = "am_puck"
    words_per_minute: int = 150
    seed: int = 42
    include_face: bool = True
    facial_backend: str = "emage"
    arms_only: bool = False
    exclude_head_motion: bool = False
    upright_posture: bool = True
    speech_backend: str = "kokoro"
    speech_speed: float = 1.0
    speech_session_folder: str = ""

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any], *, check_input_file: bool = True
    ) -> "MotionRequest":
        audio_path = data.get("audioPath", "")
        sentence = data.get("sentence", "")
        # Previously saved Unity requests explicitly named a macOS voice.
        default_backend = "macos" if data.get("voice", "am_puck") != "am_puck" else "kokoro"
        speech_backend = data.get("speechBackend", default_backend)
        if speech_backend not in ("kokoro", "macos"):
            raise ValueError("Unknown speech engine.")
        voice = data.get("voice", "am_puck" if speech_backend == "kokoro" else "Samantha")
        if not isinstance(audio_path, str) or not isinstance(sentence, str):
            raise ValueError("Sentence and audioPath must be strings.")
        if not isinstance(voice, str) or not voice.strip():
            raise ValueError("A speech voice is required.")
        if speech_backend == "kokoro" and voice != "am_puck":
            raise ValueError("Kokoro speech currently uses the am_puck male voice.")
        speed = data.get("speechSpeed", 1.0)
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not math.isfinite(speed)
            or not 0.5 <= speed <= 2
        ):
            raise ValueError("Kokoro speech speed must be between 0.5 and 2.0.")
        session_folder = data.get("speechSessionFolder", "")
        if not isinstance(session_folder, str):
            raise ValueError("Speech session folder must be a string.")
        audio_path = audio_path.strip()
        sentence = "" if audio_path else sentence.strip()
        if check_input_file and audio_path and not Path(audio_path).is_file():
            raise ValueError("Choose an existing WAV audio file.")
        if not sentence and not audio_path:
            raise ValueError("Enter a sentence or choose a WAV audio file.")
        if len(sentence) > 1000:
            raise ValueError("Please keep the sentence under 1,000 characters.")
        rate = int(data.get("wordsPerMinute", 150))
        if not 80 <= rate <= 250:
            raise ValueError("Speech rate must be between 80 and 250 words per minute.")
        backend = data.get("facialBackend", "emage")
        if backend not in ("audio2face", "emage"):
            raise ValueError("Unknown facial animation source.")
        seed = int(data.get("seed", 42))
        if not 0 <= seed < 2**32:
            raise ValueError("Seed must be between 0 and 2**32 - 1.")
        flags = {}
        for wire, name, default in [
            ("includeFace", "include_face", True),
            ("armsOnly", "arms_only", False),
            ("excludeHeadMotion", "exclude_head_motion", False),
            ("uprightPosture", "upright_posture", True),
        ]:
            value = data.get(wire, default)
            if not isinstance(value, bool):
                raise ValueError(f"{wire} must be a JSON boolean.")
            flags[name] = value
        return cls(
            sentence=sentence,
            audio_path=audio_path,
            voice=voice,
            speech_backend=speech_backend,
            speech_speed=float(speed),
            speech_session_folder=session_folder,
            words_per_minute=rate,
            seed=seed,
            facial_backend=backend,
            **flags,
        )


@dataclass(frozen=True)
class AudioTiming:
    speech_seconds: float
    playback_seconds: float
    output_frames: int
    inference_frames: int
    trailing_silence_seconds: float

    def to_mapping(self) -> JsonObject:
        return dict(
            speechSeconds=self.speech_seconds,
            playbackSeconds=self.playback_seconds,
            outputFrames=self.output_frames,
            inferenceFrames=self.inference_frames,
            trailingSilenceSeconds=self.trailing_silence_seconds,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "AudioTiming":
        return cls(
            float(data["speechSeconds"]),
            float(data["playbackSeconds"]),
            int(data["outputFrames"]),
            int(data["inferenceFrames"]),
            float(data["trailingSilenceSeconds"]),
        )


@dataclass(frozen=True)
class PreparedAudio:
    playback: FloatArray
    inference: FloatArray
    timing: AudioTiming


@dataclass(frozen=True)
class HumanMotion:
    poses: FloatArray
    expressions: FloatArray
    trans: FloatArray

    def arrays(self) -> dict[str, FloatArray]:
        return dict(poses=self.poses, expressions=self.expressions, trans=self.trans)


@dataclass(frozen=True)
class RetargetedBody:
    angles: FloatArray
    human: FloatArray
    parents: npt.NDArray[np.integer[Any]]
    metrics: JsonObject


@dataclass(frozen=True)
class FacialAnimation:
    preview_file: str
    video_file: str
    model_report: JsonObject | None
    dependency: str
