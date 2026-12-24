#!/usr/bin/env bash
# Independent sequential KL experiments; never reuses the original training session.
set -euo pipefail
motion_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
motion_python=${COMMU_PYTHON:-/home/minh/miniforge3/envs/commu-voice-2-action/bin/python}
motion_session=${COMMU_TMUX_SESSION:-commu-kl-ablation}
[[ -x "$motion_python" ]] || { echo "Conda Python not found: $motion_python" >&2; exit 1; }
if tmux has-session -t "$motion_session" 2>/dev/null; then
    echo "Experiment session already exists: tmux attach -t $motion_session" >&2
    exit 1
fi
cd -- "$motion_repo"
if [[ ${1:-} == --resume-suite && $# == 2 ]]; then
    motion_suite=$(realpath -- "$2")
elif [[ $# == 0 ]]; then
    motion_suite="$motion_repo/outputs/robot_motion_prior/kl_ablation_$(date -u +%Y%m%dT%H%M%SZ)"
    "$motion_python" -m robot_motion_prior.scripts.kl_experiments --output "$motion_suite" --prepare-only
else
    echo "Usage: $0 [--resume-suite /absolute/suite/path]" >&2
    exit 1
fi
printf -v motion_command '%q ' env PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 "$motion_python" -m robot_motion_prior.scripts.kl_experiments --output "$motion_suite" --resume-suite
printf -v motion_script 'cd -- %q; set -o pipefail; %s 2>&1 | tee -a -- %q; motion_code=${PIPESTATUS[0]}; printf "\nExperiment suite exit code: %%s\n" "$motion_code"; exit "$motion_code"' "$motion_repo" "$motion_command" "$motion_suite/suite.console.log"
printf -v motion_tmux_command 'bash -c %q' "$motion_script"
tmux new-session -d -s "$motion_session" -c "$motion_repo"
tmux set-option -t "$motion_session" remain-on-exit on
tmux respawn-pane -k -t "$motion_session:0.0" "$motion_tmux_command"
printf 'Session: %s\nSuite: %s\nAttach: tmux attach -t %s\n' "$motion_session" "$motion_suite" "$motion_session"
