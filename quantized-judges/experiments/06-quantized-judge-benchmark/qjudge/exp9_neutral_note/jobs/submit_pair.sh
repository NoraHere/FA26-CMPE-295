#!/bin/bash
# Print (default) or submit the two independent one-GPU jobs of one Experiment 9 run.
#   bash qjudge/exp9_neutral_note/jobs/submit_pair.sh <smoke|full> <run_id> <bank_dir> <bank_sha256> [extra score.py args]
#   SUBMIT=1 SBATCH_ARGS="--exclude=cs002 --time=00:30:00" bash qjudge/exp9_neutral_note/jobs/submit_pair.sh smoke smoke-... <bank_dir> <sha>
# Nothing is submitted unless SUBMIT=1.  Run from the repository root.  SBATCH_ARGS goes to both jobs, so the
# two get identical resources.
set -euo pipefail
if [ "$#" -lt 4 ]; then
  echo "usage: $0 <smoke|full> <run_id> <bank_dir> <bank_sha256> [extra score.py args]" >&2
  exit 64
fi
mode=$1; run_id=$2; bank_dir=$3; bank_sha=$4
shift 4
for cond in bf16 tao_w4; do
  cmd=(sbatch --job-name="qj_nn_${cond}" ${SBATCH_ARGS:-} qjudge/exp9_neutral_note/jobs/neutral_note.sbatch
       "$cond" "$mode" "$run_id" "$bank_dir" "$bank_sha" "$@")
  if [ "${SUBMIT:-0}" = 1 ]; then
    "${cmd[@]}"
  else
    echo "DRY RUN (set SUBMIT=1 to submit): ${cmd[*]}"
  fi
done
