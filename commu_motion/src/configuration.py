"""Explicit filesystem and timing configuration for the local runtime."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimePaths:
    """Locate existing assets without moving recordings or model checkpoints."""

    project_root: Path

    @classmethod
    def discover(cls, root: str | Path | None = None) -> "RuntimePaths":
        return cls(Path(root).resolve() if root else Path(__file__).resolve().parents[2])

    @property
    def legacy_tools(self) -> Path:
        return self.project_root / "emage_face_test"

    @property
    def legacy_source(self) -> Path:
        return self.legacy_tools / "src"

    @property
    def assets(self) -> Path:
        return self.legacy_tools / "assets"

    @property
    def emage_weights(self) -> Path:
        return self.assets / "emage_audio"

    @property
    def emage_source(self) -> Path:
        return self.project_root / "third_party/character-policy"

    @property
    def smplx_model(self) -> Path:
        return self.assets / "emage_evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz"

    @property
    def approved_reference(self) -> Path:
        return self.project_root / "commu_motion/config/neutral_pose_fit.json"

    @property
    def posture_profile(self) -> Path:
        return self.legacy_tools / "config/posture_offsets.json"

    @property
    def kokoro_interpreter(self) -> Path:
        return self.project_root / ".venv-kokoro-tts/bin/python"

    @property
    def kokoro_model(self) -> Path:
        return self.assets / "kokoro_82m_bf16"

    @property
    def speech_sessions(self) -> Path:
        return self.project_root / "outputs/emage_sentence/.speech_sessions"


@dataclass(frozen=True)
class MotionSettings:
    """Fixed rates required by the installed EMAGE and robot representations."""

    sample_rate: int = 16000
    fps: int = 30
    minimum_audio_seconds: int = 4
    maximum_audio_seconds: int = 60
    inference_window_frames: int = 64
    seed_frames: int = 4
    body_channels: int = 9
    facial_channels: int = 5
    tool_timeout_seconds: int = 900
