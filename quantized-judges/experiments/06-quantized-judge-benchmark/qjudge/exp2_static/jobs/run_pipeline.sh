#!/bin/bash
# Submit fidelity, static scoring, best-of-N and the analysis as one Slurm dependency
# graph.  Run from the repository root:
#
#   qjudge/exp2_static/jobs/run_pipeline.sh                       # bank already built
#   BUILD_BANK=1 qjudge/exp2_static/jobs/run_pipeline.sh          # rebuild the bank first
#   CONDITIONS="bf16 tao_w4" qjudge/exp2_static/jobs/run_pipeline.sh
#
# torchao quantizes at load time, so there is no separate quantize stage for the
# core precision axis -- every condition is just a different Judge construction.
# (GPTQ and plain RTN checkpoints come from qjudge.core.simquant; see simquant.sbatch.)
#
# Chain:  [bank] -> fidelity(bf16 reference) -> fidelity(quantized)
#         [bank] -> static_eval + bon (all conditions)  -> analyze
set -euo pipefail
cd "$(dirname "$0")/../../.."
source env/env.sh

MODELS=${MODELS:-"qwen3-1.7b qwen3-4b"}
CONDITIONS=${CONDITIONS:-"bf16 tao_w8 tao_w4"}
PARTITIONS=${PARTITIONS:-"development locked discovery"}
# STAGES lets you re-run part of the graph, e.g. after changing the judge scoring
# code:  STAGES="static bon" qjudge/exp2_static/jobs/run_pipeline.sh
STAGES=${STAGES:-"fidelity static bon"}
has() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
sb() { sbatch --parsable "$@"; }

BANK_DEP=""
if [ "${BUILD_BANK:-0}" = "1" ]; then
  BANK=$(sb qjudge/exp1_bank/jobs/bank.sbatch)
  BANK_DEP="--dependency=afterok:$BANK"
  echo "bank=$BANK"
else
  echo "bank: using the existing $QJUDGE_ROOT/banks/bank.jsonl"
fi

ALL_IDS=""

# --- fidelity: the BF16 reference must land before any quantized comparison ---
if has fidelity; then
for m in $MODELS; do
  ref=$(sb ${BANK_DEP:-} qjudge/exp2_static/jobs/fidelity.sbatch --model "$m" --condition bf16)
  ALL_IDS="$ALL_IDS $ref"
  echo "fidelity $m bf16(ref) = $ref"
  for c in $CONDITIONS; do
    [ "$c" = "bf16" ] && continue
    id=$(sb --dependency=afterok:"$ref" qjudge/exp2_static/jobs/fidelity.sbatch --model "$m" --condition "$c")
    ALL_IDS="$ALL_IDS $id"
    echo "fidelity $m $c = $id"
  done
done
fi

# --- static profiling + best-of-N for every condition ------------------------
for m in $MODELS; do
  for c in $CONDITIONS; do
    if has static; then
      s=$(sb ${BANK_DEP:-} qjudge/exp2_static/jobs/static.sbatch --model "$m" --condition "$c" --partitions $PARTITIONS)
      ALL_IDS="$ALL_IDS $s"; echo "static $m $c = $s"
    fi
    if has bon; then
      b=$(sb ${BANK_DEP:-} qjudge/exp3_best_of_n/jobs/bon.sbatch --model "$m" --condition "$c")
      ALL_IDS="$ALL_IDS $b"; echo "bon    $m $c = $b"
    fi
  done
done

# --- analyze: afterany, so a single failed condition still yields a report ---
ALL_IDS=$(echo $ALL_IDS)
A=$(sb --dependency=afterany:"${ALL_IDS// /:}" qjudge/exp2_static/jobs/analyze.sbatch)
echo "analyze=$A (afterany: partial results still produce a report)"
echo
echo "watch:  squeue -u \$USER"
echo "report: $QJUDGE_ROOT/runs/analysis/a1_report.md"
