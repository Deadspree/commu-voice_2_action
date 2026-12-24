"""Application service coordinating audio, independent workers, and clip export."""

import sys
import time
from pathlib import Path

from .audio import LocalSpeechSynthesizer, SpeechAudioService
from .configuration import RuntimePaths
from .contracts import JsonObject, MotionRequest
from .export import RobotClipAssembler
from .processes import ParallelWorkerPool
from .storage import JobProgress, JobStore, ToolRunner


class MotionPipeline:
    """Run a job with injectable services; model work stays inside worker processes."""

    def __init__(
        self,
        paths: RuntimePaths,
        audio: SpeechAudioService | None = None,
        workers: ParallelWorkerPool | None = None,
        assembler: RobotClipAssembler | None = None,
    ):
        self.paths = paths
        self.audio = (
            audio
            if audio is not None
            else SpeechAudioService(LocalSpeechSynthesizer(paths, ToolRunner(paths.project_root)))
        )
        self.workers = workers if workers is not None else ParallelWorkerPool()
        self.assembler = assembler if assembler is not None else RobotClipAssembler(paths)

    def run(self, request_path: str | Path) -> JsonObject:
        request_path = Path(request_path).resolve()
        store = JobStore(request_path.parent)
        began = time.monotonic()
        request = MotionRequest.from_mapping(store.read_json(request_path.name))
        store.ensure_fresh()
        progress = JobProgress(store)
        prepared = self.audio.prepare(request, store, progress)
        progress.worker("body", "queued", "Starting EMAGE body worker…")
        progress.worker(
            "face",
            "queued" if request.include_face else "skipped",
            "Starting facial worker…" if request.include_face else "Facial motion disabled.",
        )
        names = ("body", "face") if request.include_face else ("body",)
        commands = {
            name: [
                sys.executable,
                "-u",
                "-m",
                "commu_motion",
                "--project-root",
                str(self.paths.project_root),
                "--request",
                str(request_path),
                "--worker",
                name,
            ]
            for name in names
        }
        pids = self.workers.run(
            commands,
            store.folder,
            progress=progress.publish_workers,
            on_started=lambda ids: store.write_json("worker_processes.json", ids),
        )
        progress.overall(
            "merge",
            "Both motion workers finished. Checking and merging playback…"
            if request.include_face
            else "Body worker finished. Checking playback…",
        )
        report = self.assembler.publish(store, request, prepared.timing, pids, began)
        progress.overall(
            "done",
            "Ready — both workers completed and playback is merged."
            if request.include_face
            else "Ready — body motion generated.",
        )
        return report
