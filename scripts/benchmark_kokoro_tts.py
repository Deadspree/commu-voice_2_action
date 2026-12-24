"""Time the explicitly requested Kokoro model and save local voice samples.

Uses the same prompts as the Qwen benchmark. No application or robot playback
is started. Model and text-processing assets must already be installed.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import resource
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from benchmark_qwen_tts import CASES

MODEL_REPO = "mlx-community/Kokoro-82M-bf16"
MODEL_REVISION = "a71e4d38b236d968966a2002c4c895dbd12b1c3c"
VOICES = ("af_heart", "af_bella", "am_puck")


def download_model(folder):
    from huggingface_hub import HfApi, snapshot_download

    selected = {"config.json", "kokoro-v1_0.safetensors"} | {
        f"voices/{voice}.safetensors" for voice in VOICES
    }
    info = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION, files_metadata=True)
    files = {entry.rfilename: entry.size for entry in info.siblings if entry.rfilename in selected}
    if set(files) != selected:
        raise RuntimeError("Kokoro snapshot is missing required model/voice files.")
    snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=folder,
        allow_patterns=sorted(selected),
        max_workers=3,
    )
    (folder / "download_provenance.json").write_text(
        json.dumps(
            {
                "repo": MODEL_REPO,
                "revision": info.sha,
                "files": files,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n"
    )


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=root / "emage_face_test/assets/kokoro_82m_bf16"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs/emage_sentence/kokoro_tts_benchmark_20261224",
    )
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    model_dir = args.model_dir.resolve()
    os.environ["HF_HOME"] = str(root / "emage_face_test/.cache/kokoro_hf")
    if args.download_only:
        download_model(model_dir)
        return
    if not (model_dir / "config.json").is_file():
        parser.error("Download the Kokoro model first with --download-only.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    began = time.perf_counter()
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    import spacy
    from mlx_audio.tts.utils import load_model

    import_seconds = time.perf_counter() - began
    if not mx.metal.is_available():
        raise RuntimeError("Metal GPU is unavailable.")
    if not spacy.util.is_package("en_core_web_sm"):
        raise RuntimeError(
            "Install en_core_web_sm before timing; downloads must not affect inference."
        )
    began = time.perf_counter()
    model = load_model(str(model_dir))
    mx.synchronize()
    load_seconds = time.perf_counter() - began
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "chip": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
            "macos": platform.mac_ver()[0],
            "metal": str(mx.default_device()),
        },
        "model_path": str(model_dir),
        "model_provenance": json.loads((model_dir / "download_provenance.json").read_text()),
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "mlx",
                "mlx-metal",
                "mlx-audio",
                "misaki",
                "spacy",
                "en-core-web-sm",
                "espeakng-loader",
                "torch",
                "soundfile",
                "numpy",
            )
        },
        "python": platform.python_version(),
        "language": "American English",
        "speed": 1.0,
        "import_seconds": import_seconds,
        "model_load_seconds": load_seconds,
        "runs": [],
        "method": (
            "Same prompts as Qwen; one resident Kokoro model. Cold first generation includes "
            "English pronunciation pipeline setup and first-use GPU work. Warm trials average "
            "two complete generations per prompt. GPU synchronized before stopping timers; "
            "WAV writing timed separately; all model/voice/pronunciation assets predownloaded. "
            "RTF = inference seconds / audio seconds. Other applications remain running."
        ),
    }

    def publish():
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    def run(case, trial, voice="af_heart", cold=False, audition=False):
        filename = f"{voice}_{case}_{'cold' if cold else f'warm_{trial}'}.wav"
        mx.random.seed(20261224)
        mx.synchronize()
        began = time.perf_counter()
        chunks = []
        phoneme_count = 0
        segment_count = 0
        sample_rate = None
        for result in model.generate(
            text=CASES[case],
            voice=str(model_dir / "voices" / f"{voice}.safetensors"),
            lang_code="a",
            speed=1.0,
        ):
            mx.eval(result.audio)
            chunks.append(result.audio)
            phoneme_count += result.token_count
            segment_count += 1
            sample_rate = result.sample_rate
        mx.synchronize()
        seconds = time.perf_counter() - began
        if not chunks:
            raise RuntimeError("Kokoro returned no speech.")
        wav = np.concatenate([np.asarray(chunk).reshape(-1) for chunk in chunks])
        if not len(wav) or not np.isfinite(wav).all() or np.max(np.abs(wav)) == 0:
            raise RuntimeError("Kokoro returned empty, nonfinite or silent speech.")
        if model._get_pipeline("a").g2p.fallback is None:
            raise RuntimeError("English out-of-dictionary pronunciation fallback is unavailable.")
        duration = len(wav) / sample_rate
        began = time.perf_counter()
        sf.write(output / filename, wav, sample_rate, subtype="PCM_16")
        write_seconds = time.perf_counter() - began
        row = {
            "case": case,
            "trial": trial,
            "voice": voice,
            "cold": cold,
            "audition": audition,
            "text": CASES[case],
            "words": len(CASES[case].split()),
            "inference_seconds": seconds,
            "audio_seconds": duration,
            "rtf": seconds / duration,
            "audio_seconds_per_inference_second": duration / seconds,
            "wav_write_seconds": write_seconds,
            "sample_rate": sample_rate,
            "samples": len(wav),
            "segments": segment_count,
            "phoneme_count": phoneme_count,
            "mlx_peak_memory_bytes": mx.get_peak_memory(),
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "wav": filename,
        }
        report["runs"].append(row)
        publish()
        print(json.dumps(row), flush=True)

    publish()
    print(
        json.dumps({"import_seconds": import_seconds, "model_load_seconds": load_seconds}),
        flush=True,
    )
    run("short", 0, cold=True)
    for case in CASES:
        for trial in range(1, args.repeats + 1):
            run(case, trial)
    for voice in VOICES[1:]:
        run("greeting", 1, voice=voice, audition=True)
    report["warm_summary"] = {
        case: {
            "mean_inference_seconds": statistics.mean(row["inference_seconds"] for row in rows),
            "mean_audio_seconds": statistics.mean(row["audio_seconds"] for row in rows),
            "mean_rtf": statistics.mean(row["rtf"] for row in rows),
        }
        for case in CASES
        if (
            rows := [
                row
                for row in report["runs"]
                if row["case"] == case and not row["cold"] and not row["audition"]
            ]
        )
    }
    report["process_cold_first_wav_seconds"] = (
        import_seconds
        + load_seconds
        + report["runs"][0]["inference_seconds"]
        + report["runs"][0]["wav_write_seconds"]
    )
    publish()
    packages = "\n".join(
        sorted(
            f"{dist.metadata['Name']}=={dist.version}"
            for dist in importlib.metadata.distributions()
        )
    )
    (output / "environment.txt").write_text(packages + "\n")
    print("BENCHMARK_COMPLETE " + str(output / "results.json"), flush=True)


if __name__ == "__main__":
    main()
