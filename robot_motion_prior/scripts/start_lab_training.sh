#!/usr/bin/env bash
# Starts a fresh V2 run in tmux, or resumes a chosen V2 checkpoint.
set -euo pipefail
motion_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
motion_python=${COMMU_PYTHON:-/home/minh/miniforge3/envs/commu-voice-2-action/bin/python}
motion_session=${COMMU_TMUX_SESSION:-commu-motion-prior}
if [[ ! -x "$motion_python" ]]; then
    echo "Conda Python not found: $motion_python" >&2
    exit 1
fi
if tmux has-session -t "$motion_session" 2>/dev/null; then
    echo "Training session already exists. Attach with: tmux attach -t $motion_session" >&2
    exit 1
fi
cd -- "$motion_repo"
if [[ ${1:-} == --resume ]]; then
    if [[ $# != 2 ]]; then echo "Usage: $0 --resume /absolute/path/checkpoints/last.pt" >&2; exit 1; fi
    motion_checkpoint=$(realpath -- "$2")
    motion_run=$(dirname -- "$(dirname -- "$motion_checkpoint")")
    motion_args=(-m robot_motion_prior.train --resume "$motion_checkpoint")
else
    if [[ $# != 0 ]]; then echo "Usage: $0 [--resume /absolute/path/checkpoints/last.pt]" >&2; exit 1; fi
    motion_run="$motion_repo/outputs/robot_motion_prior/lab_$(date -u +%Y%m%dT%H%M%SZ)"
    if [[ -e "$motion_run" ]]; then echo "Run already exists: $motion_run" >&2; exit 1; fi
    motion_args=(-m robot_motion_prior.train --config "$motion_repo/robot_motion_prior/configs/lab_server.yaml" --run-dir "$motion_run")
fi
mkdir -p -- "$motion_repo/outputs/robot_motion_prior"
motion_log="${motion_run}.console.log"
printf -v motion_command '%q ' env PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 "$motion_python" "${motion_args[@]}"
printf -v motion_script 'cd -- %q; set -o pipefail; %s 2>&1 | tee -a -- %q; motion_code=${PIPESTATUS[0]}; printf "\nTraining exit code: %%s\n" "$motion_code"; exit "$motion_code"' "$motion_repo" "$motion_command" "$motion_log"
# Keep the finished tmux pane available, including failures, for inspection.
printf -v motion_tmux_command 'bash -c %q' "$motion_script"
tmux new-session -d -s "$motion_session" -c "$motion_repo"
tmux set-option -t "$motion_session" remain-on-exit on
tmux respawn-pane -k -t "$motion_session:0.0" "$motion_tmux_command"
printf 'Session: %s\nRun: %s\nLog: %s\nAttach: tmux attach -t %s\n' "$motion_session" "$motion_run" "$motion_log" "$motion_session"
