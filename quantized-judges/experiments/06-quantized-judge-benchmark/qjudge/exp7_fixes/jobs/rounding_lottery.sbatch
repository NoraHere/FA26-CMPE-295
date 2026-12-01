#!/bin/bash
# Addendum R: the 16 shifted grids rounded another way.
#   sbatch --job-name=qj_r_<key>_<rounding> qjudge/exp7_fixes/jobs/rounding_lottery.sbatch <key> <hadamard|gptq> [<home model dir>]
# With a third argument the weights are staged on node-local disk, as in family_lottery.sbatch.
#SBATCH --job-name=qj_round
#SBATCH --partition=nsfqs,gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/rounding_%x_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
if [ $# -ge 3 ]; then
  loc=/tmp/qj_${SLURM_JOB_ID}
  avail=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
  [ "$avail" -lt 40 ] && loc=/dev/shm/qj_${SLURM_JOB_ID}
  mkdir -p "$loc"
  source env/net.sh     # sets its own EXIT trap
  python3 env/stage_model.py "$3" "$loc"
  pkill -u "$USER" -f "ssh .*-D 127.0.0.1:$QJ_SOCKS_PORT coe-hpc1" || true
  unset ALL_PROXY HTTPS_PROXY HTTP_PROXY https_proxy http_proxy
  trap 'rm -rf "$loc"' EXIT                                       # replaces net.sh's trap
  export QJUDGE_LOCAL_MODELS="$loc" HF_HUB_OFFLINE=1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m qjudge.exp6_lottery.lottery score --model "$1" --rounding "$2"
