#!/bin/bash
# Run any qjudge module on a CPU node (submit from the repository root):
#   sbatch env/cpu.sbatch qjudge.exp6_lottery.lottery analyze --model qwen3-8b
#SBATCH --job-name=qj_cpu
#SBATCH --partition=cpuqs
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/cpu_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
mod=$1; shift
python -m "$mod" "$@"
