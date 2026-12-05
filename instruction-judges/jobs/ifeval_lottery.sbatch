#!/bin/bash
#SBATCH --job-name=ifeval_lottery
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=/home/019111677/judgebench/logs/%x-%j.out

# IFEval rounding lottery (docs/ifeval_lottery_preregistration.md): score one judge on BF16 plus one family
# of the team's 16 shifted grids, notes included. Resumable. Stats afterwards on CPU (ifeval_lottery_stats.py).
#   FAMILY=rtn   bf16, s00..s15, i8s00..i8s15     (INT4 lottery + INT8 control)
#   FAMILY=gptq  bf16, gptq-s00..gptq-s15
#   FAMILY=mnr   bf16, mnr-s00..mnr-s15
# Usage: MODEL=/home/019111677/models/Qwen3-4B FAMILY=rtn sbatch jobs/ifeval_lottery.sbatch
# Smoke: MODEL=... FAMILY=mnr GRIDS=2 RUN=ifeval_lottery_smoke_mnr \
#        EXTRA="--limit-items 16 --calib-samples 16 --tune-problems 4" sbatch jobs/ifeval_lottery.sbatch
set -euo pipefail
cd /home/019111677/judgebench
source env.sh

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=index,name,memory.used,compute_mode --format=csv

MODEL=${MODEL:-/home/019111677/models/Qwen3-4B}
FAMILY=${FAMILY:-rtn}
GRIDS=${GRIDS:-16}
TAG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')
RUN=${RUN:-ifeval_lottery_${TAG}_${FAMILY}}
CONDS=bf16
for i in $(seq 0 $((GRIDS - 1))); do
    g=$(printf "s%02d" "$i")
    case "$FAMILY" in
        rtn) CONDS="$CONDS,$g" ;;
        gptq|mnr) CONDS="$CONDS,$FAMILY-$g" ;;
        *) echo "unknown FAMILY=$FAMILY"; exit 1 ;;
    esac
done
[ "$FAMILY" = rtn ] && for i in $(seq 0 $((GRIDS - 1))); do CONDS="$CONDS,$(printf "i8s%02d" "$i")"; done
echo "run $RUN: $CONDS"
python ifeval_score.py --model-path "$MODEL" --conditions "$CONDS" --with-notes --run-name "$RUN" ${EXTRA:-}
