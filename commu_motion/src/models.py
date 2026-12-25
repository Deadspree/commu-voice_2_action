"""Lazy adapter for the installed, unmodified EMAGE model and decoder."""

import os
import sys
from typing import Protocol

import numpy as np

from .configuration import RuntimePaths
from .contracts import FloatArray, HumanMotion


class MotionGenerator(Protocol):
    def generate(self, audio: FloatArray, frame_count: int, seed: int = 42) -> HumanMotion: ...


class EmageMotionGenerator:
    """Own EMAGE inference; load heavyweight dependencies only when requested."""

    def __init__(self, paths: RuntimePaths):
        self.paths = paths

    def generate(self, audio: FloatArray, frame_count: int, seed: int = 42) -> HumanMotion:
        import torch

        source = str(self.paths.emage_source)
        if source not in sys.path:
            sys.path.insert(0, source)
        from models.emage_audio import EmageAudioModel, EmageVAEConv, EmageVQModel, EmageVQVAEConv

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.manual_seed(seed)
        np.random.seed(seed)
        weights = self.paths.emage_weights
        model = EmageAudioModel.from_pretrained(str(weights), local_files_only=True).eval()
        parts = {
            name + "_model": EmageVQVAEConv.from_pretrained(
                str(weights / "emage_vq" / name), local_files_only=True
            ).eval()
            for name in ("face", "upper", "hands", "lower")
        }
        parts["global_model"] = EmageVAEConv.from_pretrained(
            str(weights / "emage_vq/global"), local_files_only=True
        ).eval()
        decoder = EmageVQModel(**parts).eval()
        if model.cfg.audio_sr != 16000 or model.cfg.pose_fps != 30:
            raise ValueError("Unexpected EMAGE audio/motion rates.")
        with torch.inference_mode():
            prediction = model.inference(
                torch.from_numpy(audio)[None], torch.zeros(1, 1, dtype=torch.long), decoder
            )
            controls = {}
            for part, short in (("face", "f"), ("upper", "u"), ("hands", "h"), ("lower", "l")):
                if getattr(model.cfg, "c" + short) > 0:
                    controls[part + "_index"] = prediction["cls_" + part].argmax(-1)
                elif getattr(model.cfg, "l" + short) > 0:
                    controls[part + "_latent"] = prediction["rec_" + part]
            decoded = decoder.decode(
                **controls, get_global_motion=True, ref_trans=torch.zeros(1, 3)
            )
        arrays = {
            key: decoded[name][0].cpu().numpy()
            for key, name in (
                ("poses", "motion_axis_angle"),
                ("expressions", "expression"),
                ("trans", "trans"),
            )
        }
        if min(len(value) for value in arrays.values()) < frame_count:
            raise ValueError("EMAGE returned fewer frames than the speech requires.")
        arrays = {key: value[:frame_count].copy() for key, value in arrays.items()}
        if not all(np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("EMAGE returned non-finite motion.")
        return HumanMotion(**arrays)
