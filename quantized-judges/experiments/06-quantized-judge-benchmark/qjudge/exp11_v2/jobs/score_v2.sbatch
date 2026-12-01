#!/bin/bash
# Score the dataset-v2 math bank with one (model, condition).  Submit from the repository root:
#   sbatch qjudge/exp11_v2/jobs/score_v2.sbatch qwen3-8b bf16
#   for c in bf16 tao_w8 tao_w4; do sbatch qjudge/exp11_v2/jobs/score_v2.sbatch qwen3-8b $c; done
# Other GPU: sbatch --gres=gpu:a100:1 ...   Resubmit the same command after a timeout: finished items are skipped.
# Extra arguments after MODEL CONDITION go to score_v2.py (e.g. --bank PATH, --partitions development locked).
# v2.1 math:  sbatch qjudge/exp11_v2/jobs/score_v2.sbatch qwen3-8b bf16 --bank $QJUDGE_ROOT/banks/math_v21_bank.jsonl --tag v21math
# MCQ:        sbatch qjudge/exp11_v2/jobs/score_v2.sbatch qwen3-8b bf16 --bank $QJUDGE_ROOT/banks/mcq_v1_bank.jsonl --prompt mcq --tag mcqv1
#             (outputs go to $QJUDGE_ROOT/runs/<tag>/<model>__<condition>__<tag>.jsonl; default tag v2math)
# Needs $QJUDGE_ROOT/banks/math_v2_bank.jsonl (copy datasets/v2/export/math_v2_bank.jsonl there first).
#SBATCH --job-name=qj_v2score
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/score_v2_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
model=$1; cond=$2; shift 2
python -m qjudge.exp11_v2.score_v2 --model "$model" --condition "$cond" "$@"
