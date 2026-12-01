#!/bin/bash
# Addendum C, step 1: generate natural candidates (GPU), then label them in the sandbox (node CPUs),
# then build banks/code_bank.jsonl.  One H100 node; sandbox needs unprivileged user namespaces.
#SBATCH --job-name=qj_codebank
#SBATCH --partition=nsfqs,gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/codebank_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
python -m qjudge.exp8_code.codesandbox selftest          # abort before any generated code runs if isolation fails
loc=/tmp/qj_${SLURM_JOB_ID}; mkdir -p "$loc"
source env/net.sh
python3 env/stage_model.py "$QJUDGE_ROOT/models/base/deepseek-coder-6.7b-instruct" "$loc"
pkill -u "$USER" -f "ssh .*-D 127.0.0.1:$QJ_SOCKS_PORT coe-hpc1" || true
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY https_proxy http_proxy
trap 'rm -rf "$loc"' EXIT
export QJUDGE_LOCAL_MODELS="$loc" HF_HUB_OFFLINE=1
for g in qwen3-1.7b smollm2-1.7b deepseek-coder-6.7b; do
  python -m qjudge.exp8_code.codebank gen --generator "$g" --batch-size 16
done
python -m qjudge.exp8_code.codebank label --workers 30
python -m qjudge.exp8_code.codebank build
