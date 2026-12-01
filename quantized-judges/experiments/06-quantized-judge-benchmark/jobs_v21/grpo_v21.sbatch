#!/bin/bash
# GRPO seeds for the v2.1 sweep: EXACTLY the pilot settings (protocols/grpo-pilot-protocol-001.md;
# pilot run_config.json: tag pilot, lr 1e-4, 200 steps, 16 problems x 8 samples, eval-n 250,
# final partitions development + locked, built-in GSM8K split).  No --problems-file here on purpose,
# so new seeds are directly comparable with pilot seeds 0 and 1.  Re-audit on Platinum is done later
# on the CPU:  python -m qjudge.exp10_grpo.analyze_grpo --tag pilot --problems-file ...
#
# Submit from the repository root (two arms = two processes on the one H100, as in the pilot):
#   sbatch jobs_v21/grpo_v21.sbatch 2 gold bf16
#   sbatch jobs_v21/grpo_v21.sbatch 2 gptq_w4 tao_w4
# Args: SEED ARM [ARM] [extra train.py args].  GRPO_TAG=... overrides the tag (default pilot).
# --resume is always on: after a timeout or crash submit the SAME command again; finished runs do
# nothing, unfinished ones continue from their last checkpoint (written every 25 steps).
# Outputs: $QJUDGE_ROOT/runs/grpo/<tag>/<arm>__seed<k>/
#SBATCH --job-name=qj_grpo21
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/grpo21_%j.log
set -uo pipefail
[ $# -ge 2 ] || { echo "usage: grpo_v21.sbatch SEED ARM [ARM] [extra args]" >&2; exit 2; }
seed=$1; shift
specs=(); extra=()
for a in "$@"; do
  case "$a" in
    gold|bf16|gptq_w4|tao_w4) specs+=("$a:$seed") ;;
    *) extra+=("$a") ;;
  esac
done
[ ${#specs[@]} -ge 1 ] && [ ${#specs[@]} -le 2 ] || { echo "give one or two arms (max two processes per H100)" >&2; exit 2; }
exec bash "$SLURM_SUBMIT_DIR/qjudge/exp10_grpo/jobs/grpo.sbatch" "${specs[@]}" \
  --tag "${GRPO_TAG:-pilot}" --lr 1e-4 --max-steps 200 --final-partitions development locked \
  --resume ${extra[@]+"${extra[@]}"}
