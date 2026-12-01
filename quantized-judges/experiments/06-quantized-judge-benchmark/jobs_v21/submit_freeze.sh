#!/bin/bash
# Sealed pass after the freeze (protocols/v21-static-protocol-001.md, section "Freeze"): the same static jobs with
# no --partitions, so every row not yet scored (locked + fresh_locked) is added to the existing score files.
# Short jobs first; tao_w4 last.
set -euo pipefail
cd ~/qjudge-295a/qjudge-code
B=$HOME/qjudge/banks; SC=qjudge/exp11_v2/jobs/score_v2.sbatch; P="-p nsfq,gpuqs --time=12:00:00"
sub() { sbatch --parsable "$@"; }
three() { local m=$1 c=$2
  sub $P $SC $m $c --bank $B/code_v1_bank.jsonl --prompt code --tag codev1
  sub $P $SC $m $c --bank $B/mcq_v1_bank.jsonl --prompt mcq --tag mcqv1
  sub $P $SC $m $c --bank $B/math_v21_bank.jsonl --tag v21math
}
for c in bf16 tao_w8 gptq_w4 gptaq_w4 rtn_w4 tao_w4; do for m in qwen3-4b qwen3-8b phi-4-mini; do three $m $c; done; done
