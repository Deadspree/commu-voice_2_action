# CommU motion application

The Python application code lives in `src/`. Audio preparation,
model inference, posture correction, IK, workers and clip export are separate
services. Framework tests live in `../tests/framework/` and architecture details
are in [the architecture guide](../docs/architecture/speech_motion.md).

From the repository root, register the two local packages in your existing
Conda environment without changing dependencies:

```sh
python -m pip install --no-deps --config-settings editable_mode=strict -e ./commu_motion -e ./emage_face_test
python -m commu_motion --help
```

The package mappings preserve `commu_motion` and `emage_face_test` imports while
keeping source files directly in `src/`. Strict editable installs link these
files without copying them. Rerun the install command after adding new modules.
Unity keeps its configured interpreter and scene menu.
