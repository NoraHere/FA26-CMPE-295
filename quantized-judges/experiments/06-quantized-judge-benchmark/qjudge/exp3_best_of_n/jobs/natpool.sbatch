#!/bin/bash
# Generate K=32 natural samples per problem (GPU).  Submit from the repository root:
#   sbatch qjudge/exp3_best_of_n/jobs/natpool.sbatch --generator infamily
#   sbatch qjudge/exp3_best_of_n/jobs/natpool.sbatch --generator nonqwen
# Other GPU type (command-line options override the #SBATCH lines below):
#   sbatch --gres=gpu:h100:1 --partition=gpuqs qjudge/exp3_best_of_n/jobs/natpool.sbatch ...
# Resumable: resubmit the same command after a timeout and finished problems are skipped.
#SBATCH --job-name=qj_natpool
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/natpool_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
python -m qjudge.exp3_best_of_n.natpool "$@"
