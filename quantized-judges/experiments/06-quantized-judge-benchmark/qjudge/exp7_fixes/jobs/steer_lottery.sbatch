#!/bin/bash
# Addendum T: steered rounding on the 16 GPTQ-grid offsets.
#   sbatch qjudge/exp7_fixes/jobs/steer_lottery.sbatch <key> <frac> [extra lottery args]
#   frac 0 -> <key>_gptqgrid_mn2, 0.5 -> <key>_gptqgrid_st50
#SBATCH --job-name=qj_steer
#SBATCH --partition=nsfqs,gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=10:00:00
#SBATCH --output=logs/steer_%x_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
key=$1; frac=$2; shift 2
python -m qjudge.exp6_lottery.lottery score --model "$key" --rounding gptq --steer "$frac" "$@"
