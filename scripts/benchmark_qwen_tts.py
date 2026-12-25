"""Benchmark the explicitly selected Qwen3-TTS model locally on Apple Silicon.

Run with .venv-qwen-tts/bin/python after downloading the model. This script does
not contact or play audio on the robot, and it leaves the application unchanged.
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

CASES = {
    "short": "Hello! I'm CommU. It's lovely to meet you.",
    "greeting": (
        "Hello! I am CommU. It is wonderful to meet you. "
        "I am excited to show you how I can move while speaking, "
        "and I hope we can have a lovely conversation together."
    ),
    "paragraph": (
        "Welcome! I am very happy you are here today. My name is CommU, "
        "and I enjoy meeting new people and learning about their ideas. "
        "While we talk, you will see me move my head and arms to go along "
        "with my words. If something makes you curious, please ask me about it. "
        "We can take our time, explore something interesting, and have a "
        "friendly conversation together. Shall we get started?"
    ),
}
STYLE = "Speak warmly and cheerfully, with expressive, natural conversational intonation."
MODEL_REPO = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
MODEL_REVISION = "41d3337e8b7f2843a75841595fc14e4b9a7a4b96"


def download_model(folder):
    """Download the exact benchmark snapshot, independently of inference timing."""
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION, files_metadata=True)
    snapshot_download(repo_id=MODEL_REPO, revision=MODEL_REVISION, local_dir=folder, max_workers=3)
    manifest = {
        "repo": MODEL_REPO,
        "revision": info.sha,
        "files": {entry.rfilename: entry.size for entry in info.siblings},
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    (folder / "download_provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


def hardware_value(name):
    return subprocess.check_output(["sysctl", "-n", name], text=True).strip()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=root / "emage_face_test/assets/qwen3_tts_1.7b_customvoice_8bit",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs/emage_sentence/qwen_tts_benchmark_20261224",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--voice", default="Ryan")
    parser.add_argument("--style", default=STYLE)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download the pinned model without running inference.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    model_dir = args.model_dir.resolve()
    os.environ["HF_HOME"] = str(root / "emage_face_test/.cache/qwen_hf")
    if args.download_only:
        download_model(model_dir)
        return
    if not (model_dir / "config.json").is_file():
        parser.error("Download the Qwen model before benchmarking.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Measurements must never include model/network downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    began = time.perf_counter()
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    import_seconds = time.perf_counter() - began
    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal GPU is unavailable; refusing to mislabel a CPU benchmark.")
    load_start = time.perf_counter()
    model = load_model(str(model_dir))
    mx.synchronize()
    load_seconds = time.perf_counter() - load_start
    if model.config.tts_model_type != "custom_voice" or model.config.tts_model_size != "1b7":
        raise ValueError("This benchmark requires the selected 1.7B CustomVoice model.")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "chip": hardware_value("machdep.cpu.brand_string"),
            "memory_bytes": int(hardware_value("hw.memsize")),
            "macos": platform.mac_ver()[0],
            "metal": str(mx.default_device()),
        },
        "model_path": str(model_dir),
        "model_provenance": json.loads((model_dir / "download_provenance.json").read_text()),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("mlx", "mlx-metal", "mlx-audio", "transformers", "numpy", "soundfile")
        },
        "python": platform.python_version(),
        "voice": args.voice,
        "language": "English",
        "instruct": args.style,
        "seed": 20261224,
        "max_tokens": args.max_tokens,
        "sampling": "Model generation_config.json defaults",
        "import_seconds": import_seconds,
        "model_load_seconds": load_seconds,
        "runs": [],
        "method": (
            "One resident model; cold first generation then repeated warm full-WAV generations. "
            "GPU synchronized around wall-clock inference; WAV writing timed separately. "
            "Downloads excluded. RTF = inference seconds / audio seconds; lower is faster. "
            "Cold refers to this process, not a cleared operating-system file cache. "
            "Other applications remain running."
        ),
    }

    def publish():
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    def run(case, trial, cold=False):
        text = CASES[case]
        filename = f"{case}_{'cold' if cold else f'warm_{trial}'}.wav"
        mx.random.seed(report["seed"])
        mx.synchronize()
        start = time.perf_counter()
        chunks = []
        tokens = 0
        sample_rate = None
        for result in model.generate_custom_voice(
            text=text,
            speaker=args.voice,
            language="English",
            instruct=args.style,
            max_tokens=args.max_tokens,
            stream=False,
        ):
            mx.eval(result.audio)
            chunks.append(result.audio)
            sample_rate = result.sample_rate
            tokens += result.token_count
        mx.synchronize()
        inference_seconds = time.perf_counter() - start
        if not chunks:
            raise RuntimeError("Qwen produced no audio.")
        wav = np.concatenate([np.asarray(chunk).reshape(-1) for chunk in chunks])
        if not len(wav) or not np.isfinite(wav).all() or np.max(np.abs(wav)) == 0:
            raise RuntimeError("Qwen output is empty, silent or nonfinite.")
        duration = len(wav) / sample_rate
        write_start = time.perf_counter()
        sf.write(output / filename, wav, sample_rate, subtype="PCM_16")
        write_seconds = time.perf_counter() - write_start
        row = {
            "case": case,
            "cold": cold,
            "trial": trial,
            "text": text,
            "words": len(text.split()),
            "inference_seconds": inference_seconds,
            "audio_seconds": duration,
            "rtf": inference_seconds / duration,
            "audio_seconds_per_inference_second": duration / inference_seconds,
            "wav_write_seconds": write_seconds,
            "sample_rate": sample_rate,
            "samples": len(wav),
            "token_count": tokens,
            "token_limit_reached": tokens >= args.max_tokens,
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
    report["warm_summary"] = {
        case: {
            "mean_inference_seconds": statistics.mean(row["inference_seconds"] for row in rows),
            "mean_audio_seconds": statistics.mean(row["audio_seconds"] for row in rows),
            "mean_rtf": statistics.mean(row["rtf"] for row in rows),
        }
        for case in CASES
        if (rows := [row for row in report["runs"] if row["case"] == case and not row["cold"]])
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
