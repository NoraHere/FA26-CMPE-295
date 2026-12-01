#!/bin/bash
# Run any qjudge module on one GPU (submit from the repository root):
#   sbatch [--time=HH:MM:SS] env/gpu.sbatch qjudge.exp5_injection.trapscore --model qwen3-8b --condition bf16
#SBATCH --job-name=qj_gpu
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/gpu_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
mod=$1; shift
python -m "$mod" "$@"
