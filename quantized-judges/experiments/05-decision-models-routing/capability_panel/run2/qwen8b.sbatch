#!/usr/bin/env bash
#SBATCH --job-name=cap002-qwen8b
#SBATCH --partition=gpuqs
#SBATCH --nodelist=g18
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/SJSU_ID/capability-panel-002/run002/slurm-%j.out
#SBATCH --error=/home/SJSU_ID/capability-panel-002/run002/slurm-%j.err
set -euo pipefail
cd /home/SJSU_ID/capability-panel-002/run002
test ! -e execution.started
(set -o noclobber; date -u > execution.started)
printf 'Slurm job=%s allocated_GPUs=%s visible_GPUs=%s host=%s\n' "$SLURM_JOB_ID" "${SLURM_JOB_GPUS:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}" "$(hostname)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
/home/SJSU_ID/judge-int4-001/venv/bin/python verify-staged.py
exec /home/SJSU_ID/judge-int4-001/venv/bin/python runner.py \
 --backend bf16 --chat-mode qwen3-no-thinking \
 --model /home/SJSU_ID/qjudge/models/base/Qwen3-8B \
 --tokenizer /home/SJSU_ID/qjudge/models/base/Qwen3-8B \
 --inputs requests.jsonl --output qwen8b-001
