"""Compile and check the joint scene in an isolated Unity project using fake HTTP."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--body-playback",
        action="store_true",
        help="Check speech/body hardware integration with fake HTTP.",
    )
    parser.add_argument(
        "--unity",
        type=Path,
        default=Path("/Applications/Unity/Hub/Editor/6000.5.5f1/Unity.app/Contents/MacOS/Unity"),
    )
    args = parser.parse_args()
    if not args.unity.is_file():
        parser.error("Pass --unity with the installed Unity editor executable.")
    root = Path(__file__).resolve().parents[2]
    source = root / "simulation/unity/commu"
    folder = Path(tempfile.mkdtemp(prefix="commu-joint-check-"))
    clone = folder / "unity"
    for name in ("Assets", "ProjectSettings"):
        shutil.copytree(source / name, clone / name)
    (clone / "Packages").mkdir()
    manifest = json.loads((source / "Packages/manifest.json").read_text())
    manifest["dependencies"] = {
        key: value
        for key, value in manifest["dependencies"].items()
        if key.startswith("com.unity.modules.")
        or key
        in (
            "com.unity.inputsystem",
            "com.unity.render-pipelines.universal",
            "com.unity.ugui",
        )
    }
    (clone / "Packages/manifest.json").write_text(json.dumps(manifest, indent=2))
    harness = (
        "HardwareBodyPlaybackValidation" if args.body_playback else "CommUJointCheckValidation"
    )
    shutil.copy2(
        root / f"tests/unity/{harness}.cs", clone / f"Assets/CommU/JointCheck/Editor/{harness}.cs"
    )
    environment = {}
    for key, value in os.environb.items():
        try:
            environment[key.decode("utf-8")] = value.decode("utf-8")
        except UnicodeDecodeError:
            continue
    environment.update(
        LANG="en_US.UTF-8",
        LC_ALL="en_US.UTF-8",
        COMMU_JOINT_CHECK_OUTPUT=str(folder / "results"),
        COMMU_BODY_ROOT=str(root),
    )
    command = [
        str(args.unity),
        "-batchmode",
        "-projectPath",
        str(clone),
        "-executeMethod",
        f"{harness}.Run",
        "-screen-width",
        "1440",
        "-screen-height",
        "1000",
        "-logFile",
        str(folder / "unity.log"),
    ]
    print(f"Isolated check and results: {folder}", flush=True)
    raise SystemExit(subprocess.run(command, env=environment, check=False).returncode)


if __name__ == "__main__":
    main()
