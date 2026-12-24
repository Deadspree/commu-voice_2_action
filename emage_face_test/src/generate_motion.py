"""Run the official pretrained EMAGE components on a short WAV, locally."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
sys.path.insert(0, str(ROOT.parent / "third_party/character-policy"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio",
        type=Path,
        default=ROOT.parent
        / "third_party/character-policy/examples/audio/2_scott_0_103_103_28s.wav",
    )
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/emage")
    args = parser.parse_args()
    if args.seconds < 4:
        parser.error("Use at least four seconds of speech for this test.")
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from emage_utils.motion_io import beat_format_save
    from models.emage_audio import EmageAudioModel, EmageVAEConv, EmageVQModel, EmageVQVAEConv

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    weights = ROOT / "assets/emage_audio"
    model = EmageAudioModel.from_pretrained(str(weights)).eval()
    parts = {
        name + "_model": EmageVQVAEConv.from_pretrained(str(weights / "emage_vq" / name)).eval()
        for name in ("face", "upper", "hands", "lower")
    }
    parts["global_model"] = EmageVAEConv.from_pretrained(str(weights / "emage_vq/global")).eval()
    decoder = EmageVQModel(**parts).eval()
    audio, _ = librosa.load(str(args.audio), sr=model.cfg.audio_sr, duration=args.seconds)
    if len(audio) < 4 * model.cfg.audio_sr:
        parser.error("Input recording contains less than four seconds.")
    args.output.mkdir(parents=True, exist_ok=True)
    sf.write(args.output / "speech.wav", audio, model.cfg.audio_sr)
    with torch.inference_mode():
        prediction = model.inference(
            torch.from_numpy(audio)[None],
            torch.zeros(1, 1, dtype=torch.long),
            decoder,
            masked_motion=None,
            mask=None,
        )
        controls = {}
        for part, short in (("face", "f"), ("upper", "u"), ("hands", "h"), ("lower", "l")):
            if getattr(model.cfg, "c" + short) > 0:
                controls[part + "_index"] = prediction["cls_" + part].argmax(dim=-1)
            elif getattr(model.cfg, "l" + short) > 0:
                controls[part + "_latent"] = prediction["rec_" + part]
        decoded = decoder.decode(**controls, get_global_motion=True, ref_trans=torch.zeros(1, 3))
    poses = decoded["motion_axis_angle"][0].numpy()
    beat_format_save(
        str(args.output / "motion.npz"),
        poses,
        expressions=decoded["expression"][0].numpy(),
        trans=decoded["trans"][0].numpy(),
        upsample=30 // model.cfg.pose_fps,
    )
    data = np.load(args.output / "motion.npz")
    print(f"Saved {len(data['poses'])} frames to {args.output / 'motion.npz'}", flush=True)


if __name__ == "__main__":
    main()
