#!/bin/bash
# Round 3 grid lottery, several models in sequence on one GPU:
#   sbatch qjudge/exp6_lottery/jobs/lottery_pair.sbatch qwen3-4b phi-4-mini
#SBATCH --job-name=qj_lot
#SBATCH --partition=nsfqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/lottery_%j.log
set -uo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
rc=0
for m in "$@"; do
  python -m qjudge.exp6_lottery.lottery score --model "$m" || rc=1     # one model failing must not skip the next
done
exit $rc
