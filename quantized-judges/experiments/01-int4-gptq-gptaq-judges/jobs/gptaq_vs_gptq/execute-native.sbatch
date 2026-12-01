#!/bin/bash
#SBATCH --job-name=int4-gptaq068-eval
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=cs001
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/home/SJSU_ID/direct-int4-judge-001/gptaq-comparison068-stage001/logs/%x-%j.log
set -euo pipefail
umask 077
test "$#" -eq 1
base=$(cd "${SLURM_SUBMIT_DIR:?}" && pwd -P)
cd "$base"
test "${SLURMD_NODENAME:-}" = cs001
test "${SLURM_JOB_GPUS:-}" = 0
test ! -e native001
test "$(sha256sum native-plan.json | cut -d' ' -f1)" = "$1"
py=/home/SJSU_ID/judge-int4-001/venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 GPTQMODEL_DISABLE_GPTQ_CUDA=1 PYTHONDONTWRITEBYTECODE=1
export J3_CODE_ROOT=$(readlink -f "$base/code")
export PYTHONPATH="$base/code/gptaq-comparison068001:$base/code/conventional-check055001:$base/code/j3-m3-qualification004:$base/code/scale-binding001:$base/code/j2-native001:$base/code/j2-export001:$base/code/j2-solve001:$base/code/j2-calibration001:$base/code/refs:$base/code"
site=$("$py" -B -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export CUDA_HOME="$site/nvidia/cu13"
export PATH="$CUDA_HOME/bin:/home/SJSU_ID/judge-int4-001/venv/bin:$PATH"
export LIBRARY_PATH=/home/SJSU_ID/judge-int4-001/native-smoke-001/toolchain/lib
construct_sha=$("$py" -B -c 'import json;print(json.load(open("native-plan.json"))["construction_plan_sha256"])')
"$py" -B -u ops/check-construction.py "$construct_sha"
"$py" -B -u ops/prepare-native.py
"$py" -B -u ops/execute-native.py "$1"
"$py" -B -u ops/check-construction.py "$construct_sha"
