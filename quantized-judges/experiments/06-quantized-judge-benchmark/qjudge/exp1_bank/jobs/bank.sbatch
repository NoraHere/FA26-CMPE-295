#!/bin/bash
#SBATCH --job-name=qj_bank
#SBATCH --partition=cpuqs
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/bank_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
python -m qjudge.exp1_bank.build_bank "$@"
