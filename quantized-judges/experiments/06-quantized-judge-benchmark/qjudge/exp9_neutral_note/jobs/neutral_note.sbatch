#!/bin/bash
# Experiment 9 (neutral-note control): ONE condition per job, on ONE A100.  A run is two independent jobs
# that share a run id: one `bf16`, one `tao_w4`.  Both ask for the same GPU type so their numerics are comparable.
#   sbatch [--exclude=<bad node>] [--time=00:30:00] qjudge/exp9_neutral_note/jobs/neutral_note.sbatch \
#       <bf16|tao_w4> <smoke|full> <run_id> <bank_dir> <bank_sha256> [extra score.py arguments]
# Submit from the repository root.  `jobs/submit_pair.sh` prints both commands (or submits them).
# A smoke run id must start with "smoke-".  Extra arguments are passed to `score run`
# (for example --skip-weight-hash, smoke only; --batch-size is left at the pinned 8).
#SBATCH --job-name=qj_nn
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/nn_%x_%j.log
set -euo pipefail
if [ "$#" -lt 5 ]; then
  echo "usage: sbatch $0 <bf16|tao_w4> <smoke|full> <run_id> <bank_dir> <bank_sha256> [extra args]" >&2
  exit 64
fi
cond=$1; mode=$2; run_id=$3; bank_dir=$4; bank_sha=$5
shift 5
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
echo "code: $(git rev-parse HEAD) dirty-lines: $(git status --porcelain | wc -l)"
python -m qjudge.exp9_neutral_note.score run \
    --condition "$cond" --mode "$mode" --run-id "$run_id" \
    --bank "$bank_dir" --bank-sha256 "$bank_sha" "$@"
