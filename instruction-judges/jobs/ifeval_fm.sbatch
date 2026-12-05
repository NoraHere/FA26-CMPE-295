#!/bin/bash
#SBATCH --job-name=ifeval_fm
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=16:00:00
#SBATCH --output=/home/019111677/judgebench/logs/%x-%j.out

# Verdict-budgeted 4-bit judges on IFEval (docs/ifeval_fm_preregistration.md): H5 / FM / EVB b425 on the 16
# team shifted grids. mn2 keeps three gradient sets on the GPU, so it needs an 80 GB H100 (q-judge: A100-40GB
# is not enough for Qwen3-8B).
#   STEP=selftest                                        synthetic checks, no model
#   STEP=alloc  MODEL=...                                development-only widths -> results/ifeval_fm_<tag>/alloc.json
#   STEP=run    MODEL=... CONFIG=h5|fm|evb425            BF16 + 16 grids -> results/ifeval_fm_<tag>_<config>/
# Smoke: STEP=alloc EXTRA="--smoke --mine 32 --calib-samples 16"
#        STEP=run CONFIG=fm EXTRA="--limit-items 16 --grids 1 --calib-samples 16 --dev-n 8"
set -euo pipefail
cd /home/019111677/judgebench
source env.sh

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=index,name,memory.used,compute_mode --format=csv

STEP=${STEP:-selftest}
MODEL=${MODEL:-/home/019111677/models/Qwen3-8B}
CONFIG=${CONFIG:-fm}
echo "step $STEP model $MODEL config $CONFIG extra ${EXTRA:-}"
python ifeval_fm.py "$STEP" --model-path "$MODEL" --config "$CONFIG" ${EXTRA:-}
