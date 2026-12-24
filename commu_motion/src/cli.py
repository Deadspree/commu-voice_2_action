"""Command-line composition root and signal/error boundary for Unity jobs."""

import argparse
import os
import signal
import traceback
from pathlib import Path

from .configuration import RuntimePaths
from .processes import GenerationCancelled
from .storage import JobProgress, JobStore


def configure_runtime_environment(paths: RuntimePaths) -> None:
    """Keep model assets local; invoked explicitly, never as an import side effect."""
    defaults = dict(
        HF_HOME=str(paths.legacy_tools / ".cache/huggingface"),
        TRANSFORMERS_CACHE=str(paths.legacy_tools / ".cache/huggingface/hub"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MPLCONFIGDIR=str(paths.legacy_tools / ".cache/matplotlib"),
    )
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def _cancel(signum: int, frame: object) -> None:
    raise GenerationCancelled("Generation cancelled.")


def _record_failure(store: JobStore, worker: str | None, error: Exception) -> None:
    if not store.folder.exists():
        return
    store.path(f"{worker}_worker_error.log" if worker else "error.log").write_text(
        traceback.format_exc(), encoding="utf-8"
    )
    progress = JobProgress(store)
    if worker:
        progress.worker(worker, "error", str(error))
        return
    details = []
    for name in ("body", "face"):
        if store.path(f"{name}_status.json").exists():
            item = store.read_json(f"{name}_status.json")
            if item["stage"] == "error":
                details.append(f"{name}: {item['message']}")
    progress.overall("error", "; ".join(details) or str(error))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synchronized CommU speech/body/facial playback."
    )
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--worker", choices=("body", "face"))
    args = parser.parse_args()
    paths = RuntimePaths.discover(args.project_root)
    configure_runtime_environment(paths)
    store = JobStore(args.request.resolve().parent)
    signal.signal(signal.SIGTERM, _cancel)
    signal.signal(signal.SIGINT, _cancel)
    try:
        if args.worker:
            from .contracts import AudioTiming, MotionRequest
            from .workers import BodyMotionWorker, FacialMotionWorker

            request = MotionRequest.from_mapping(
                store.read_json(args.request.name), check_input_file=False
            )
            timing = AudioTiming.from_mapping(store.read_json("worker_input.json")["timing"])
            worker = BodyMotionWorker(paths) if args.worker == "body" else FacialMotionWorker(paths)
            worker.run(store, request, timing)
        else:
            try:
                os.setsid()
            except PermissionError:
                pass
            store.write_json("process_group.json", dict(pid=os.getpid(), pgid=os.getpgrp()))
            from .pipeline import MotionPipeline

            MotionPipeline(paths).run(args.request)
    except GenerationCancelled:
        progress = JobProgress(store)
        if args.worker:
            progress.worker(args.worker, "cancelled", "Worker cancelled.")
        else:
            progress.overall("cancelled", "Generation cancelled.")
        raise SystemExit(143) from None
    except Exception as error:
        _record_failure(store, args.worker, error)
        raise
