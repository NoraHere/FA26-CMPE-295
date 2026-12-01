#!/bin/bash
# Smoke test on one GPU: the judge loads, label parity passes, thinking is off.
#   sbatch env/smoke.sbatch --model qwen3-4b --condition bf16
#SBATCH --job-name=qj_smoke
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=logs/smoke_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
python -m qjudge.core.smoke_judge "$@"
