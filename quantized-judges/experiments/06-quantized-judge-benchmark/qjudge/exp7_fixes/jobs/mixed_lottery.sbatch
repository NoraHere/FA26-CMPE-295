#!/bin/bash
# Addendum M (stage 2): sensitivity or one mixed-precision configuration.
#   sbatch qjudge/exp7_fixes/jobs/mixed_lottery.sbatch <key> sensitivity
#   sbatch --dependency=afterok:<sens job> qjudge/exp7_fixes/jobs/mixed_lottery.sbatch <key> <sens10|sens25|rand10|heur10>
#   sbatch --dependency=afterok:<sens job> qjudge/exp7_fixes/jobs/mixed_lottery.sbatch <key> memory   (E3, packed weight GB)
#   sbatch qjudge/exp7_fixes/jobs/mixed_lottery.sbatch <key> sens10 gptq   (Addendum S: GPTQ-grid + W8 on sens10)
#   sbatch qjudge/exp7_fixes/jobs/mixed_lottery.sbatch <key> neutral [gptq]  (Addendum N: margin-neutral rounding)
#SBATCH --job-name=qj_mixed
#SBATCH --partition=nsfqs,gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/mixed_%x_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "$2" = sensitivity ]; then
  python -m qjudge.exp7_fixes.mixedprec --model "$1"
elif [ "$2" = neutral ]; then
  python -m qjudge.exp6_lottery.lottery score --model "$1" --neutral --rounding "${3:-rtn}"
elif [ "$2" = memory ]; then
  python -m qjudge.exp7_fixes.mixedprec --model "$1" --memory
else
  python -m qjudge.exp6_lottery.lottery score --model "$1" --mixed "$2" --rounding "${3:-rtn}"
fi
