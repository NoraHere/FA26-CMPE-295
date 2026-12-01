#!/bin/bash
#SBATCH --job-name=qj_simq
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/simquant_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
python -m qjudge.core.simquant "$@"
