#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p outputs/ace_retargeting dataset/ace_human/assets
rm -f outputs/ace_retargeting/setup.exit
exec > >(tee -a outputs/ace_retargeting/setup.log) 2>&1
trap 'code=$?; echo "$code" > outputs/ace_retargeting/setup.exit' EXIT
ace_python=${COMMU_PYTHON:-/home/minh/miniforge3/envs/commu-voice-2-action/bin/python}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
if [[ -f ace_retargeting_smplx_neutral.npz ]]; then
    mv ace_retargeting_smplx_neutral.npz dataset/ace_human/assets/SMPLX_NEUTRAL_2020.npz
fi
"$ace_python" -m ace_retargeting.download_beat2 --output dataset/BEAT2
if [[ ! -f dataset/ace_human/beat2_v1/manifest.json ]]; then
    "$ace_python" -m ace_retargeting.prepare --raw dataset/BEAT2 --model dataset/ace_human/assets/SMPLX_NEUTRAL_2020.npz --output dataset/ace_human/beat2_v1
fi
"$ace_python" -m unittest discover -s ace_retargeting/tests -v
ace_smoke="outputs/ace_retargeting/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
"$ace_python" -m ace_retargeting.train --human dataset/ace_human/beat2_v1 --run "$ace_smoke" --updates 2 --device cuda --smoke
printf 'SETUP_READY\nSmoke run: %s\n' "$ace_smoke"
