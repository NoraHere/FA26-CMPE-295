#!/bin/bash
#SBATCH --job-name=qjudge-fmevb
#SBATCH --partition=gpuqs,condo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Team Experiment 10 (FM, EVB, H5 control) on TruthfulQA, RB2 Factuality and JudgeBench knowledge (fm_evb.py).
# Array index = judge * 4 + variant. Run fm4 first (it computes and caches the attribution J), then the rest:
#   sbatch --array=0,4,8,12 run_fmevb.sbatch ; then the others with --dependency=afterok:<jobid>
# H100: 8B judges hold model + 3 dev-set gradients + frozen masks on the GPU during mn2.
# Smoke: FMEVB_SMOKE=1 sbatch --array=0 --export=ALL,FMEVB_SMOKE=1 run_fmevb.sbatch

RUNS=("Qwen3-4B" "Qwen3-8B" "Qwen2.5-7B-Instruct" "Phi-4-mini-instruct")
VARS=("fm4" "evb425" "evb625" "h5")
M=${RUNS[$((SLURM_ARRAY_TASK_ID / 4))]}
Q=${VARS[$((SLURM_ARRAY_TASK_ID % 4))]}
SUF=""; [[ -n "${FMEVB_SMOKE:-}" ]] && SUF="-smoke"

module purge
module load python3/3.12.12 ml/lambda/gpu-ai ml/torch/2.6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=~/qjudge/pylib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
echo "model $M variant $Q suffix '$SUF'"
python -u ~/qjudge/scripts/fact_eval.py --model ~/qjudge/models/$M --quant $Q --suffix=$SUF
