"""Run optional model/Unity integration checks in an isolated copy of the scene."""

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
        "--unity",
        type=Path,
        default=Path("/Applications/Unity/Hub/Editor/6000.5.5f1/Unity.app/Contents/MacOS/Unity"),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    if not args.unity.is_file():
        parser.error("Pass --unity with the installed Unity editor executable.")
    source = root / "simulation/unity/commu"
    required = [
        root / "outputs/emage_sentence/audio2face_example_20261215/result.json",
        root / "outputs/emage_sentence/audio2face_example_20261215/speech_raw.wav",
        root / "outputs/emage_sentence/upright_greeting_20261222/result.json",
        root / ".venv-emage/bin/python",
        root / ".venv-kokoro-tts/bin/python",
        root / "emage_face_test/assets/kokoro_82m_bf16/voices/am_puck.safetensors",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Optional integration assets are missing: " + ", ".join(missing))
    clone = Path(tempfile.mkdtemp(prefix="commu-framework-unity-"))
    for name in ("Assets", "ProjectSettings"):
        shutil.copytree(source / name, clone / name)
    (clone / "Packages").mkdir()
    manifest = json.loads((source / "Packages/manifest.json").read_text())
    manifest["dependencies"] = {
        key: value
        for key, value in manifest["dependencies"].items()
        if key.startswith("com.unity.modules.")
        or key
        in ("com.unity.inputsystem", "com.unity.render-pipelines.universal", "com.unity.ugui")
    }
    (clone / "Packages/manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copy2(
        root / "tests/unity/FrameworkPlaybackValidation.cs",
        clone / "Assets/CommU/SpeechMotion/src/Editor/FrameworkPlaybackValidation.cs",
    )
    output = root / "outputs/emage_sentence/framework_refactor_validation_20261222"
    output.mkdir(parents=True, exist_ok=True)
    (output / "result.txt").unlink(missing_ok=True)
    environment = {}
    for key, value in os.environb.items():
        try:
            environment[key.decode("utf-8")] = value.decode("utf-8")
        except UnicodeDecodeError:
            continue
    environment.update(LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8", COMMU_VALIDATION_ROOT=str(root))
    command = [
        str(args.unity),
        "-batchmode",
        "-projectPath",
        str(clone),
        "-executeMethod",
        "FrameworkPlaybackValidation.Run",
        "-logFile",
        str(output / "unity.log"),
    ]
    print(f"Validation clone: {clone}", flush=True)
    raise SystemExit(subprocess.run(command, env=environment).returncode)


if __name__ == "__main__":
    main()
