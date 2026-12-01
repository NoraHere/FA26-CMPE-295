#!/bin/bash
# Score one (model, condition) on a natural 32-pool file (GPU).  Submit from the repository root:
#   sbatch qjudge/exp3_best_of_n/jobs/bon32.sbatch qwen3-8b bf16
#   sbatch qjudge/exp3_best_of_n/jobs/bon32.sbatch qwen3-8b tao_w4 pools32_nonqwen
# Positional args: MODEL CONDITION [POOLS_STEM=pools32_infamily] [extra bon.py args...]
# Other GPU: sbatch --gres=gpu:a100:1 ...   Loop: for c in bf16 tao_w8 tao_w4; do sbatch ... qwen3-8b $c; done
# Outputs: $QJUDGE_ROOT/runs/bon/<model>__<cond>__<POOLS_STEM>.{items.jsonl,sweep.json,selections.jsonl}
#SBATCH --job-name=qj_bon32
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/bon32_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
model=$1; cond=$2; stem=${3:-pools32_infamily}
shift $(( $# < 3 ? $# : 3 ))
python -m qjudge.exp3_best_of_n.bon --model "$model" --condition "$cond" \
    --pools-file "$QJUDGE_ROOT/banks/$stem.jsonl" --partitions development locked \
    --batch-size 32 "$@"
