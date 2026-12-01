#!/bin/bash
# Addendum C, step 2: score the code bank with the SAME recipes as math for one family.
#   sbatch --time=HH:MM:SS qjudge/exp8_code/jobs/code_lottery.sbatch <judge key> "w4 [w8] [gptq]"
#SBATCH --job-name=qj_code
#SBATCH --partition=nsfqs,gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/code_%x_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
for r in $2; do
  case $r in
    w4)   python -m qjudge.exp6_lottery.lottery score --task code --model "$1" ;;
    w8)   python -m qjudge.exp6_lottery.lottery score --task code --model "$1" --bits 8 ;;
    gptq) python -m qjudge.exp6_lottery.lottery score --task code --model "$1" --gptq-seeds 8 ;;
  esac
done
