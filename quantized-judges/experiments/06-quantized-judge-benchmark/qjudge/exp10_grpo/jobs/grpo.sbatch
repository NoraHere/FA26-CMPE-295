#!/bin/bash
# Run several GRPO (arm, seed) trainings as parallel processes on ONE GPU.  Submit from the repo root:
#   sbatch qjudge/exp10_grpo/jobs/grpo.sbatch gold:0 bf16:0 gptq_w4:0 tao_w4:0 --tag pilot --lr 1e-4 --max-steps 200
# Spec = arm:seed[:--opt=value,--opt=value]   (per-process options, e.g. gold:0:--lr=3e-5,--tag=lr3e-5)
# Any other argument is passed through to every process (put them after the specs).
# Another GPU: sbatch --gres=gpu:a100:1 ...      Resubmit with --resume to continue unfinished runs.
#SBATCH --job-name=qj_grpo
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/grpo_%j.log
set -uo pipefail
source "$SLURM_SUBMIT_DIR/env/env.sh"
qjudge_activate
cd "$QJUDGE_CODE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=3

specs=(); extra=()
for a in "$@"; do
  if [[ "$a" =~ ^[A-Za-z0-9_]+:[0-9]+(:.*)?$ ]]; then specs+=("$a"); else extra+=("$a"); fi
done
[ ${#specs[@]} -gt 0 ] || { echo "no arm:seed specs given" >&2; exit 2; }

pids=(); names=(); i=0
for spec in "${specs[@]}"; do
  IFS=: read -r arm seed per <<< "$spec"
  per_args=(); [ -n "${per:-}" ] && IFS=, read -r -a per_args <<< "$per"
  log="logs/grpo_${SLURM_JOB_ID}_${arm}_seed${seed}_${i}.log"
  python -m qjudge.exp10_grpo.train --arm "$arm" --seed "$seed" ${per_args[@]+"${per_args[@]}"} ${extra[@]+"${extra[@]}"} > "$log" 2>&1 &
  pids+=($!); names+=("$spec"); i=$((i+1))
  sleep 20      # stagger model loads (shared disk, shared GPU memory ramp-up)
done
rc=0
for k in "${!pids[@]}"; do
  if ! wait "${pids[$k]}"; then echo "FAILED: ${names[$k]}" >&2; rc=1; else echo "ok: ${names[$k]}"; fi
done
nvidia-smi --query-gpu=memory.used --format=csv 2>/dev/null || true
exit $rc
