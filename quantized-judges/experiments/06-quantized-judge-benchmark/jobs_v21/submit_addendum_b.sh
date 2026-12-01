#!/bin/bash
# Addendum B of protocols/v21-static-protocol-001.md: gptaq_w4 on Qwen3-4B, Qwen3-8B and Phi-4-mini (static only).
set -euo pipefail
cd ~/qjudge-295a/qjudge-code
B=$HOME/qjudge/banks; SC=qjudge/exp11_v2/jobs/score_v2.sbatch; P="-p nsfq,gpuqs"; PARTS="--partitions discovery development"
sub() { sbatch --parsable "$@"; }
for m in "$@"; do
  b=$(sub -p nsfq --gres=gpu:h100:1 --time=04:00:00 qjudge/exp2_static/jobs/simquant.sbatch --model $m --condition gptaq_w4)
  echo "build $m $b"
  sub $P --dependency=afterok:$b $SC $m gptaq_w4 --bank $B/code_v1_bank.jsonl --prompt code --tag codev1 $PARTS
  sub $P --dependency=afterok:$b $SC $m gptaq_w4 --bank $B/mcq_v1_bank.jsonl --prompt mcq --tag mcqv1 $PARTS
  sub $P --dependency=afterok:$b $SC $m gptaq_w4 --bank $B/math_v21_bank.jsonl --tag v21math $PARTS
done
