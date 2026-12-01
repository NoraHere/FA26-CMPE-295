#!/bin/bash
# Natural best-of-32 pools for the 531 GSM8K-Platinum problems that have no natural answers yet
# (new, gold_revised and kept problems that never had pools; all partitions in the file, no status filter).
# Submit from the repository root:
#   sbatch jobs_v21/natpool_new.sbatch infamily      # Qwen3-1.7B
#   sbatch jobs_v21/natpool_new.sbatch nonqwen       # SmolLM2-1.7B-Instruct
# Needs $QJUDGE_ROOT/banks/platinum_need_natural.jsonl (copy of datasets/v2/generation/platinum/...).
# Writes $QJUDGE_ROOT/banks/pools32_<generator>_v21need.jsonl (+ .summary.json); existing
# pools32_<generator>.jsonl are never touched.  Resumable: resubmit the same command after a timeout.
# Expected: about 10 s per 8 problems on an H100 (infamily; measured on the old pools), so about 67 groups =
# 12 min plus model load for 531 problems; nonqwen not timed, assume up to 2x.
#SBATCH --job-name=qj_natnew
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/natpool_new_%j.log
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: natpool_new.sbatch infamily|nonqwen [extra args]" >&2; exit 2; }
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
gen=$1; shift
python -m qjudge.exp3_best_of_n.natpool --generator "$gen" \
    --problems-file "$QJUDGE_ROOT/banks/platinum_need_natural.jsonl" \
    --out "$QJUDGE_ROOT/banks/pools32_${gen}_v21need.jsonl" "$@"
