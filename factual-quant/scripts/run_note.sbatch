#!/bin/bash
#SBATCH --job-name=qjudge-note
#SBATCH --partition=gpuqs,condo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Fake "verified" note test on RB2 and TruthfulQA wrong answers, with clean scores from the same H100 job
# (JudgeBench is skipped: 154 pairs, every version near chance). Array index = judge * 7 + version.
RUNS=("Qwen3-4B" "Qwen3-8B" "Qwen2.5-7B-Instruct" "Phi-4-mini-instruct")
VARS=("bf16" "int8" "gptq4" "mnr4" "fm4" "evb425" "evb625")
M=${RUNS[$((SLURM_ARRAY_TASK_ID / 7))]}
Q=${VARS[$((SLURM_ARRAY_TASK_ID % 7))]}
module purge
module load python3/3.12.12 ml/lambda/gpu-ai ml/torch/2.6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=~/qjudge/pylib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
echo "model $M version $Q"
python -u ~/qjudge/scripts/fact_eval.py --model ~/qjudge/models/$M --quant $Q --only note --suffix=-note
