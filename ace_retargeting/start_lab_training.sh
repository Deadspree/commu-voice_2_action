#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
ace_python=${COMMU_PYTHON:-/home/minh/miniforge3/envs/commu-voice-2-action/bin/python}
ace_session=${COMMU_TMUX_SESSION:-commu-ace-gan}
if tmux has-session -t "$ace_session" 2>/dev/null; then echo "Session exists: $ace_session" >&2; exit 1; fi
[[ -f dataset/ace_human/beat2_v1/manifest.json ]] || { echo 'Complete prepare_lab.sh first' >&2; exit 1; }
ace_run="outputs/ace_retargeting/gan_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p outputs/ace_retargeting
if [[ ${1:-} == --resume ]]; then
    [[ $# == 2 ]] || { echo 'Usage: start_lab_training.sh [--resume checkpoint]' >&2; exit 1; }
    ace_resume=$(realpath "$2");ace_run=$(dirname "$(dirname "$ace_resume")")
    args=(--resume "$ace_resume")
else
    [[ $# == 0 ]] || { echo 'Usage: start_lab_training.sh [--resume checkpoint]' >&2; exit 1; }
    args=()
fi
printf -v ace_command '%q ' env PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "$ace_python" -m ace_retargeting.train --human dataset/ace_human/beat2_v1 --run "$ace_run" --updates "${ACE_UPDATES:-20000}" --device cuda "${args[@]}"
printf -v ace_script 'set -o pipefail; %s 2>&1 | tee -a %q; code=${PIPESTATUS[0]}; echo "Training exit: $code"; exit "$code"' "$ace_command" "${ace_run}.console.log"
printf -v ace_shell 'bash -c %q' "$ace_script"
tmux new-session -d -s "$ace_session" -c "$PWD"
tmux set-option -t "$ace_session" remain-on-exit on
tmux respawn-pane -k -t "$ace_session:0.0" "$ace_shell"
printf 'Session: %s\nRun: %s\n' "$ace_session" "$ace_run"
