"""Download pinned NVIDIA Audio2Face weights and matching mesh; verify SHA-256."""

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    manifest = json.loads((ROOT / "config/audio2face_assets.json").read_text())
    folder = ROOT / "assets/audio2face_mark_v2_3"
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        path = folder / item["file"]
        if path.exists():
            if checksum(path) != item["sha256"]:
                raise ValueError("Existing asset checksum differs: " + str(path))
        else:
            temporary = path.with_suffix(path.suffix + ".part")
            with (
                urllib.request.urlopen(item["url"], timeout=120) as response,
                temporary.open("wb") as output,
            ):
                while block := response.read(1024 * 1024):
                    output.write(block)
            if temporary.stat().st_size != item["bytes"] or checksum(temporary) != item["sha256"]:
                raise ValueError("Downloaded asset checksum differs: " + item["file"])
            temporary.replace(path)
        print("Verified " + item["file"], flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, manifest["files"]))
    (folder / "download_manifest.json").write_text(
        json.dumps(
            dict(
                repository=manifest["model"],
                revision=manifest["revision"],
                license="NVIDIA Open Model License",
                files={
                    x["file"]: dict(bytes=x["bytes"], sha256=x["sha256"]) for x in manifest["files"]
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
