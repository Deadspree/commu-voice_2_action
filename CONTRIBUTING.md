# Developing the speech-to-motion framework

The current application is `commu_motion/src/`, integrated through the Unity scene
coordinator and services documented in
[the architecture guide](docs/architecture/speech_motion.md).

Use the existing project environment. Optional developer tooling can be installed
with `python -m pip install -r requirements-dev.txt`; this does not install or replace EMAGE,
Audio2Face or GPU model environments. Unity keeps using its configured interpreter.
The core package supports Python 3.11 or later. Model-specific runtime dependencies
remain in `emage_face_test/requirements/runtime.txt` and the existing installed model runtime.

## Design rules

1. Give each service one responsibility and explicit collaborators. Pass project
   paths/settings through constructors; keep model loads and environment changes
   out of imports.
2. Use classes for state and resource ownership. Keep geometric/statistical
   transformations as small pure functions. Prefer composition and protocols to
   unrelated implementations sharing a large base class.
3. Keep CLI/UI code thin. Business logic belongs in Python services; Unity process,
   playback, video and UI responsibilities have separate owners.
4. Treat request/result JSON and Unity serialized field names as compatibility
   contracts. Preserve them or provide an intentional migration.
5. Preserve raw generated motion and record calibration/model provenance. A
   formatting or structural change must not change numerical model behavior.
6. Own process, audio/video and file resources explicitly and clean them up on
   failure, cancellation and scene teardown. Publish complete playback only after
   all enabled workers finish and their timelines validate.
7. Validate behavior through service boundaries. Use fakes for heavyweight model
   dependencies; keep unit tests independent of private assets and lab machines.
8. Keep downloaded weights, recordings, generated media and Unity cache files out
   of source control. Leave third-party implementation code unmodified.

## Required checks

From the repository root:

```sh
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

The formatter/linter configuration intentionally targets the agreed current
framework scope, not the older research projects. `.github/workflows/framework-quality.yml`
runs the same checks and C# formatting in CI.

Format C# with the pinned clang-format version using the root `.clang-format`:

```sh
clang-format -i simulation/unity/commu/Assets/CommU/SpeechMotion/src/*.cs \
  simulation/unity/commu/Assets/CommU/MotionPrior/src/EmageSentencePlayer.cs \
  simulation/unity/commu/Assets/CommU/MotionPrior/src/DirectIkComparison.cs \
  simulation/unity/commu/Assets/CommU/MotionPrior/src/MotionPriorRig.cs \
  simulation/unity/commu/Assets/CommU/MotionPrior/src/Editor/EmageSentenceSetup.cs \
  tests/unity/FrameworkPlaybackValidation.cs
```

Changes to the job protocol, playback timing, rendering lifecycle or worker
cancellation also require the optional real Unity integration check when local
assets are available: `python scripts/validate_framework_unity.py`.
