"""Owned, offline Kokoro process. Run only with the isolated Kokoro interpreter."""

import argparse
import importlib.util
import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Callable

from .configuration import RuntimePaths
from .contracts import MotionRequest
from .storage import JobStore


class SpeechCancelled(Exception):
    pass


class KokoroEngine:
    def __init__(self, paths: RuntimePaths):
        began = time.monotonic()
        if not importlib.util.find_spec("en_core_web_sm"):
            raise RuntimeError("Install Kokoro's English pronunciation model in .venv-kokoro-tts.")
        self.model_dir = paths.kokoro_model
        self.voice_file = self.model_dir / "voices/am_puck.safetensors"
        if not self.voice_file.is_file():
            raise FileNotFoundError("Kokoro Puck's downloaded voice pack is missing.")
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        if not mx.metal.is_available():
            raise RuntimeError("Kokoro needs the Mac's Metal GPU.")
        self.mx = mx
        self.model = load_model(str(self.model_dir))
        mx.synchronize()
        manifest = self.model_dir / "download_provenance.json"
        self.provenance = json.loads(manifest.read_text()) if manifest.is_file() else {}
        self.load_seconds = time.monotonic() - began

    def warmup(self):
        for result in self.model.generate(
            text="Hello.", voice=str(self.voice_file), lang_code="a", speed=1.0
        ):
            self.mx.eval(result.audio)
        self.mx.synchronize()
        if self.model._get_pipeline("a").g2p.fallback is None:
            raise RuntimeError("Kokoro's English pronunciation fallback is unavailable.")

    def synthesize(
        self,
        request: MotionRequest,
        output: Path,
        cancelled: Callable[[], bool] = lambda: False,
        native_path: Path | None = None,
    ) -> dict:
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        if request.voice != "am_puck" or request.speech_backend != "kokoro":
            raise ValueError("This worker serves Kokoro Puck speech only.")
        self.mx.synchronize()
        began = time.monotonic()
        chunks = []
        for result in self.model.generate(
            text=request.sentence,
            voice=str(self.voice_file),
            lang_code="a",
            speed=request.speech_speed,
        ):
            self.mx.eval(result.audio)
            if cancelled():
                raise SpeechCancelled()
            if result.sample_rate != 24000:
                raise ValueError("Unexpected Kokoro native sample rate.")
            chunks.append(np.asarray(result.audio).reshape(-1))
        self.mx.synchronize()
        inference_seconds = time.monotonic() - began
        if not chunks:
            raise ValueError("Kokoro did not produce speech.")
        audio = np.concatenate(chunks)
        if not len(audio) or not np.isfinite(audio).all() or not np.max(np.abs(audio)):
            raise ValueError("Kokoro returned empty, silent or invalid speech.")
        if len(audio) > 60 * 24000:
            raise ValueError("Please shorten the sentence to less than 60 seconds of speech.")
        if cancelled():
            raise SpeechCancelled()
        playback = resample_poly(audio, 2, 3).astype(np.float32)
        native_path = native_path or output.with_suffix(".native.wav")
        for path, samples, rate in ((native_path, audio, 24000), (output, playback, 16000)):
            temporary = path.with_suffix(path.suffix + ".tmp")
            sf.write(temporary, samples, rate, format="WAV", subtype="PCM_16")
            temporary.replace(path)
        return dict(
            backend="kokoro",
            voice="am_puck",
            language="a",
            speed=request.speech_speed,
            nativeSampleRate=24000,
            sampleRate=16000,
            nativeAudioFile="speech_native.wav",
            speechSeconds=len(playback) / 16000,
            inferenceSeconds=inference_seconds,
            modelLoadSeconds=self.load_seconds,
            workerPid=os.getpid(),
            model=self.provenance,
        )


def serve_session(
    paths: RuntimePaths, folder: Path, parent_pid: int = 0, engine_factory=KokoroEngine
) -> None:
    """Serve a private directory; each cancelled job is discarded independently."""
    folder = folder.resolve()
    if not folder.is_relative_to(paths.speech_sessions.resolve()):
        raise ValueError("Speech session is outside this project's session directory.")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "requests").mkdir(exist_ok=True)
    (folder / "replies").mkdir(exist_ok=True)
    store = JobStore(folder)
    shutdown = folder / "shutdown"

    def status(stage, message):
        store.write_json("status.json", dict(stage=stage, message=message, pid=os.getpid()))

    if parent_pid > 1:

        def monitor_parent():
            while True:
                try:
                    os.kill(parent_pid, 0)
                except ProcessLookupError:
                    os._exit(0)
                time.sleep(0.25)

        threading.Thread(target=monitor_parent, daemon=True).start()
    try:
        status("loading", "Loading Kokoro Puck…")
        engine = engine_factory(paths)
        engine.warmup()
        status("ready", "Kokoro Puck ready.")
        while not shutdown.exists():
            for pending in sorted((folder / "requests").glob("*.json")):
                if shutdown.exists():
                    break
                uid = pending.stem
                if len(uid) != 32 or any(c not in "0123456789abcdef" for c in uid):
                    continue
                cancelled = pending.with_suffix(".cancel")
                output = folder / "replies" / f"{uid}.wav"

                def is_cancelled(marker=cancelled):
                    return marker.exists() or shutdown.exists()

                try:
                    if is_cancelled():
                        continue
                    request = MotionRequest.from_mapping(json.loads(pending.read_text()))
                    if request.audio_path or request.speech_session_folder:
                        raise ValueError(
                            "Speech requests must contain text, not file/session inputs."
                        )
                    synthesis = engine.synthesize(request, output, cancelled=is_cancelled)
                    synthesis["execution"] = "resident"
                    if not is_cancelled():
                        store.write_json(
                            f"replies/{uid}.json", dict(ok=True, speechSynthesis=synthesis)
                        )
                except SpeechCancelled:
                    pass
                except Exception as error:
                    if not is_cancelled():
                        store.write_json(f"replies/{uid}.json", dict(ok=False, error=str(error)))
                finally:
                    pending.unlink(missing_ok=True)
                    if is_cancelled():
                        output.unlink(missing_ok=True)
                        output.with_suffix(".native.wav").unlink(missing_ok=True)
                        cancelled.unlink(missing_ok=True)
            time.sleep(0.02)
        status("stopped", "Kokoro Puck stopped.")
    except Exception as error:
        status("error", "Kokoro Puck could not start: " + str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--session-folder", type=Path)
    parser.add_argument("--parent-pid", type=int, default=0)
    parser.add_argument("--once", type=Path)
    args = parser.parse_args()
    if bool(args.once) == bool(args.session_folder):
        parser.error("Choose exactly one of --session-folder or --once.")
    paths = RuntimePaths.discover(args.project_root)
    os.environ["HF_HOME"] = str(paths.legacy_tools / ".cache/kokoro_hf")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    if args.once:
        request = MotionRequest.from_mapping(json.loads(args.once.read_text()))
        store = JobStore(args.once.parent)
        engine = KokoroEngine(paths)
        report = engine.synthesize(
            request, store.path("speech_raw.wav"), native_path=store.path("speech_native.wav")
        )
        report["execution"] = "one_shot"
        store.write_json("speech_synthesis.json", report)
    else:
        os.setsid()
        serve_session(paths, args.session_folder, args.parent_pid)


if __name__ == "__main__":
    main()
