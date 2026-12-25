"""Ownership and cancellation of the independent local worker process groups."""

import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence


class GenerationCancelled(Exception):
    """A requested stop, distinct from a worker or model failure."""


class ParallelWorkerPool:
    """Start all workers before joining and always clean up their process groups."""

    def __init__(self, poll_seconds: float = 0.1):
        self.poll_seconds = poll_seconds

    @staticmethod
    def terminate_groups(processes: Sequence[subprocess.Popen]) -> None:
        # A failed parent can exit while a renderer in its private group survives.
        # Signal every owned group, rather than only parents still running.
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 0.5
        for process in processes:
            try:
                process.wait(timeout=max(0.001, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        # An exited leader does not imply that its renderer has finished handling TERM.
        # Let the whole group settle before escalating, including reparented children.
        while time.monotonic() < deadline:
            remaining = False
            for process in processes:
                try:
                    os.killpg(process.pid, 0)
                    remaining = True
                except (ProcessLookupError, PermissionError):
                    pass
            if not remaining:
                break
            time.sleep(0.01)
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                if process.poll() is None:
                    raise
                # Some macOS sandboxes report EPERM, rather than ESRCH, after
                # the last owned group member exits. Do not mask the job failure.
                logging.getLogger(__name__).debug("Worker group %s is no longer owned", process.pid)
            process.wait(timeout=1)

    def run(
        self,
        commands: Mapping[str, Sequence[str]],
        folder: Path,
        progress: Callable[[], None] | None = None,
        on_started: Callable[[dict[str, int]], None] | None = None,
    ) -> dict[str, int]:
        processes = {}
        logs = {}
        try:
            for name, command in commands.items():
                logs[name] = (Path(folder) / f"{name}_worker.log").open("w", encoding="utf-8")
                processes[name] = subprocess.Popen(
                    command, stdout=logs[name], stderr=subprocess.STDOUT, start_new_session=True
                )
            if on_started:
                on_started({name: process.pid for name, process in processes.items()})
            while True:
                if progress:
                    progress()
                codes = {name: process.poll() for name, process in processes.items()}
                failed = next((name for name, code in codes.items() if code not in (None, 0)), None)
                if failed:
                    raise RuntimeError(
                        f"{failed.capitalize()} worker failed (exit {codes[failed]}). See {failed}_worker.log."
                    )
                if all(code == 0 for code in codes.values()):
                    break
                time.sleep(self.poll_seconds)
            if progress:
                progress()
            return {name: process.pid for name, process in processes.items()}
        finally:
            self.terminate_groups(list(processes.values()))
            for log in logs.values():
                log.close()
