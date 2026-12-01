#!/bin/bash
# Addendum F: one new family -> W4 rounding lottery, then the GPTQ calibration lottery.
#   sbatch qjudge/exp6_lottery/jobs/family_lottery.sbatch <judge key> [<home model dir to stage locally>]
# With a second argument the weights are staged on node-local disk (home quota is full)
# through a SOCKS tunnel to coe-hpc1, and removed when the job ends.
#SBATCH --job-name=qj_fam
#SBATCH --partition=nsfqs,gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=logs/family_%x_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
if [ $# -ge 2 ]; then
  loc=/tmp/qj_${SLURM_JOB_ID}
  avail=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
  [ "$avail" -lt 40 ] && loc=/dev/shm/qj_${SLURM_JOB_ID}
  mkdir -p "$loc"
  source env/net.sh     # sets its own EXIT trap
  python3 env/stage_model.py "$2" "$loc"
  pkill -u "$USER" -f "ssh .*-D 127.0.0.1:$QJ_SOCKS_PORT coe-hpc1" || true
  unset ALL_PROXY HTTPS_PROXY HTTP_PROXY https_proxy http_proxy
  trap 'rm -rf "$loc"' EXIT                                       # replaces net.sh's trap
  export QJUDGE_LOCAL_MODELS="$loc" HF_HUB_OFFLINE=1
fi
python -m qjudge.exp6_lottery.lottery score --model "$1"
python -m qjudge.exp6_lottery.lottery score --model "$1" --gptq-seeds 8
