#!/bin/bash
#SBATCH --job-name=qj_analyze
#SBATCH --partition=cpuqs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/analyze_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
python -m qjudge.exp2_static.analyze "$@"
python -m qjudge.exp2_static.plots || echo "[analyze] plotting failed (non-fatal)"
