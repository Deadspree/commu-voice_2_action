"""Job-local persistence, atomic publication, and subprocess diagnostics."""

import json
import subprocess
from pathlib import Path
from typing import Sequence

from .contracts import JsonObject


class JobStore:
    """Own one job directory; publish JSON using atomic same-directory replacement."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder).resolve()

    def path(self, name: str) -> Path:
        return self.folder / name

    def read_json(self, name: str) -> JsonObject:
        return json.loads(self.path(name).read_text(encoding="utf-8-sig"))

    def write_json(self, name: str, data: JsonObject) -> None:
        target = self.path(name)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
        )
        temporary.replace(target)

    def ensure_fresh(self) -> None:
        if self.path("result.json").exists():
            raise FileExistsError("Choose a fresh job folder.")
        if self.path("worker_input.json").exists():
            raise FileExistsError(
                "Choose a fresh job folder; an incomplete worker run already exists."
            )


class JobProgress:
    """Translate independent worker stages into the existing Unity status protocol."""

    def __init__(self, store: JobStore):
        self.store = store
        self._previous_signature: tuple | None = None

    def overall(self, stage: str, message: str) -> None:
        self.store.write_json("status.json", dict(stage=stage, message=message))
        print(message, flush=True)

    def worker(self, name: str, stage: str, message: str) -> None:
        self.store.write_json(f"{name}_status.json", dict(stage=stage, message=message))
        print(message, flush=True)

    def publish_workers(self) -> None:
        states = {name: self.store.read_json(f"{name}_status.json") for name in ("body", "face")}
        signature = tuple((name, item["stage"], item["message"]) for name, item in states.items())
        if signature == self._previous_signature:
            return
        self._previous_signature = signature
        self.store.write_json(
            "status.json",
            dict(
                stage="workers",
                message="Waiting for motion workers to finish…",
                bodyMessage=states["body"]["message"],
                faceMessage=states["face"]["message"],
            ),
        )
        print(f"Body: {states['body']['message']} | Face: {states['face']['message']}", flush=True)


class ToolRunner:
    """Run a trusted local tool without a shell and retain its job-local log."""

    def __init__(self, project_root: Path, timeout_seconds: int = 900):
        self.project_root = project_root
        self.timeout_seconds = timeout_seconds

    def run(self, arguments: Sequence[str | Path], store: JobStore) -> None:
        with store.path("tools.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                [str(value) for value in arguments],
                check=True,
                stdout=log,
                stderr=log,
                cwd=self.project_root,
                timeout=self.timeout_seconds,
            )
