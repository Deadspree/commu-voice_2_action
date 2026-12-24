"""Lightweight adapter for the isolated Kokoro runtime; no MLX imports here."""

import os
import shutil
import time
import uuid
from pathlib import Path

from .configuration import RuntimePaths
from .contracts import MotionRequest
from .storage import JobStore, ToolRunner


class KokoroSpeechSynthesizer:
    def __init__(self, paths: RuntimePaths, tools: ToolRunner, timeout_seconds: float = 180):
        self.paths = paths
        self.tools = tools
        self.timeout_seconds = timeout_seconds

    def synthesize(self, request: MotionRequest, store: JobStore) -> None:
        if request.speech_session_folder:
            self._resident(request, store)
            return
        if not self.paths.kokoro_interpreter.is_file():
            raise FileNotFoundError("Kokoro's .venv-kokoro-tts environment is missing.")
        # CLI callers without a Unity session use one owned, cancellable subprocess.
        wire = dict(
            sentence=request.sentence,
            voice=request.voice,
            speechBackend="kokoro",
            speechSpeed=request.speech_speed,
        )
        store.write_json("speech_request.json", wire)
        self.tools.run(
            [
                self.paths.kokoro_interpreter,
                "-u",
                "-m",
                "commu_motion.kokoro_runtime",
                "--project-root",
                self.paths.project_root,
                "--once",
                store.path("speech_request.json"),
            ],
            store,
        )

    def _resident(self, request: MotionRequest, store: JobStore) -> None:
        folder = Path(request.speech_session_folder).resolve()
        if not folder.is_relative_to(self.paths.speech_sessions.resolve()):
            raise ValueError("Kokoro session must belong to this project's speech sessions.")
        session = JobStore(folder)
        uid = uuid.uuid4().hex
        pending = folder / "requests" / f"{uid}.json"
        cancelled = pending.with_suffix(".cancel")
        reply = folder / "replies" / f"{uid}.json"
        audio = reply.with_suffix(".wav")
        began = time.monotonic()

        def wait():
            if time.monotonic() - began > self.timeout_seconds:
                raise TimeoutError(
                    "Kokoro speech timed out. Restart Play mode to reload the voice."
                )
            if session.path("shutdown").exists():
                raise RuntimeError("Kokoro speech session has stopped.")
            if session.path("status.json").exists():
                status = session.read_json("status.json")
                if status.get("stage") in ("error", "stopped"):
                    raise RuntimeError(status.get("message", "Kokoro speech is unavailable."))
                pid = status.get("pid")
                if isinstance(pid, int) and pid > 0:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError as error:
                        raise RuntimeError(
                            "Kokoro speech worker exited. Restart Play mode."
                        ) from error
                return status.get("stage") == "ready"
            return False

        try:
            while not wait():
                time.sleep(0.05)
            session.write_json(
                f"requests/{uid}.json",
                dict(
                    sentence=request.sentence,
                    voice=request.voice,
                    speechBackend="kokoro",
                    speechSpeed=request.speech_speed,
                ),
            )
            while not reply.exists():
                wait()
                time.sleep(0.02)
            result = session.read_json(f"replies/{uid}.json")
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "Kokoro speech generation failed."))
            temporary = store.path("speech_raw.wav.tmp")
            shutil.copyfile(audio, temporary)
            temporary.replace(store.path("speech_raw.wav"))
            shutil.copyfile(audio.with_suffix(".native.wav"), store.path("speech_native.wav"))
            store.write_json("speech_synthesis.json", result["speechSynthesis"])
        except BaseException:
            # The resident model survives a job cancellation. Its next reply is discarded.
            if pending.parent.exists():
                cancelled.touch()
            raise
        else:
            reply.unlink(missing_ok=True)
            audio.unlink(missing_ok=True)
            audio.with_suffix(".native.wav").unlink(missing_ok=True)
