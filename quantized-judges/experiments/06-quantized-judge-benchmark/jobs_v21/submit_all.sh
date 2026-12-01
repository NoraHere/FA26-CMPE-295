#!/bin/bash
# Prints (default) or submits (--go) the whole v2.1 sweep.  Run from anywhere; it cd's to the repo root.
#   bash jobs_v21/submit_all.sh          # dry run: only prints the sbatch commands
#   bash jobs_v21/submit_all.sh --go     # checks the input files exist, then calls sbatch
#   bash jobs_v21/submit_all.sh --static-rest [--go]
#        second pass, later: the same static jobs on ALL partitions. Items already scored are skipped, so this
#        only adds locked + fresh_locked. Nothing else (pools, GRPO) is submitted in this mode.
# First pass scores discovery + development only (about half of each bank): that is everything the analysis
# may look at before the freeze, and it halves the queue time.
# The account runs 2 nodes at once, so jobs are listed short first.  Times are estimates taken from
# the notes in AGENT_CONTEXT.md / PROGRESS.md (v2 math bank: about 30 min per BF16-speed job, about
# 5 h per tao_w4 job; GRPO about 85 s per step with two processes per GPU = about 4.7 h + evals);
# bank sizes on 2026-11-27: math v2.1 208,121 rows (100,987 in discovery + development; the v2 bank had 78,482),
# MCQ v1 about 12,400 rows.  So per first-pass math job: about 35-40 min at BF16 speed, about 6 h for tao_w4
# on qwen3-4b (qwen3-8b tao_w4 was never timed: 12 h limit, resubmit the same line if it times out).
set -euo pipefail
GO=0; REST=0; POOLS=0
for a in "$@"; do case "$a" in --go) GO=1;; --static-rest) REST=1;; --with-pools) POOLS=1;; *) echo "unknown argument $a" >&2; exit 2;; esac; done
PARTS=(--partitions discovery development); [ $REST = 1 ] && PARTS=()
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R="${QJUDGE_ROOT:-$HOME/qjudge}"
MATH="$R/banks/math_v21_bank.jsonl"; MCQ="$R/banks/mcq_v1_bank.jsonl"; CODE="$R/banks/code_v1_bank.jsonl"; PLAT="$R/banks/platinum_problems.jsonl"; NEED="$R/banks/platinum_need_natural.jsonl"
SCORE=qjudge/exp11_v2/jobs/score_v2.sbatch
MODELS=(qwen3-4b qwen3-8b)
FAST=(bf16 tao_w8 gptq_w4)

if [ $GO = 1 ]; then
  for f in "$MATH" "$MCQ" "$PLAT" "$NEED"; do [ -s "$f" ] || { echo "missing input $f (see docs/RUNBOOK_V21.md step 1)" >&2; exit 1; }; done
  mkdir -p logs
else
  echo "# DRY RUN: nothing is submitted.  QJUDGE_ROOT=$R"
  for f in "$MATH" "$MCQ" "$PLAT" "$NEED"; do [ -s "$f" ] || echo "# WARNING: $f not found on this machine (needed before --go)"; done
fi

run() {   # print the command; with --go also execute it
  echo "$*"
  if [ $GO = 1 ]; then "$@"; fi
}

# Natural answers for the 531 problems were generated on the local GPU on 2026-11-27 and are already in the math bank,
# so the pool jobs are off by default; --with-pools turns them back on.
if [ $REST = 0 ] && [ $POOLS = 1 ]; then
echo
echo "# ---- 1 natural pools for the 531 problems without natural answers; about 15-30 min each"
for g in infamily nonqwen; do
  run sbatch jobs_v21/natpool_new.sbatch "$g"
done
fi
echo
echo "# ---- 2 static scoring MCQ v1; BF16-speed conditions, a few minutes each"
for m in "${MODELS[@]}"; do for c in "${FAST[@]}"; do
  run sbatch $SCORE "$m" "$c" --bank "$MCQ" --prompt mcq --tag mcqv1 "${PARTS[@]}"
done; done
echo
echo "# ---- 2b static scoring code v1 (pilot domain, 1,205 rows; development + locked only): all four conditions, minutes each"
if [ -s "$CODE" ] || [ $GO = 0 ]; then for m in "${MODELS[@]}"; do for c in "${FAST[@]}" tao_w4; do
  run sbatch $SCORE "$m" "$c" --bank "$CODE" --prompt code --tag codev1 "${PARTS[@]}"
done; done; fi
echo
echo "# ---- 3 static scoring math v2.1; BF16-speed conditions, about 35-40 min each on discovery + development"
for m in "${MODELS[@]}"; do for c in "${FAST[@]}"; do
  run sbatch $SCORE "$m" "$c" --bank "$MATH" --tag v21math "${PARTS[@]}"
done; done
echo
echo "# ---- 4 tao_w4 static scoring (about 10x slower): MCQ first (under 1 h each), then math (about 6 h on qwen3-4b; 12 h limit)"
for m in "${MODELS[@]}"; do
  run sbatch --time=12:00:00 $SCORE "$m" tao_w4 --bank "$MCQ" --prompt mcq --tag mcqv1 "${PARTS[@]}"
done
for m in "${MODELS[@]}"; do
  run sbatch --time=12:00:00 $SCORE "$m" tao_w4 --bank "$MATH" --tag v21math "${PARTS[@]}"
done
if [ $REST = 0 ]; then
echo
echo "# ---- 5 GRPO seeds 2,3,4 x 4 arms, pilot settings, tag pilot; 6 jobs, about 5-6 h each (2 processes per H100)"
for s in 2 3 4; do
  run sbatch jobs_v21/grpo_v21.sbatch "$s" gold bf16
  run sbatch jobs_v21/grpo_v21.sbatch "$s" gptq_w4 tao_w4
done
fi
