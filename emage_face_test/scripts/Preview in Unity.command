#!/bin/zsh
set -eu
cd "${0:A:h}/../.."
echo 'Open Assets/Scenes/MediaPipeTracking.unity in the existing Unity project and press Play.'
echo 'Disconnect gamepads so their overrides do not affect this test.'
echo 'Press Return when Unity is playing. Ctrl+C stops the replay.'
read -r reply
source /Users/lequangminh/miniforge3/etc/profile.d/conda.sh
conda activate "${COMMU_CONDA_ENV:-commu-voice-2-action}"
python -m emage_face_test.replay_unity
echo 'Replay finished. Press Return to close.'
read -r reply
