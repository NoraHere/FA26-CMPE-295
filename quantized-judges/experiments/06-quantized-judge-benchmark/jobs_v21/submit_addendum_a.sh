#!/bin/bash
# Addendum A of protocols/v21-static-protocol-001.md: phi-4-mini (all conditions) and rtn_w4 on the Qwen3 judges.
set -euo pipefail
cd ~/qjudge-295a/qjudge-code
B=$HOME/qjudge/banks; SC=qjudge/exp11_v2/jobs/score_v2.sbatch; P="-p nsfq,gpuqs"; PARTS="--partitions discovery development"
sub() { sbatch --parsable "$@"; }
three() {  # model condition [extra sbatch args...]
  local m=$1 c=$2; shift 2
  sub $P "$@" $SC $m $c --bank $B/code_v1_bank.jsonl --prompt code --tag codev1 $PARTS
  sub $P "$@" $SC $m $c --bank $B/mcq_v1_bank.jsonl --prompt mcq --tag mcqv1 $PARTS
  sub $P "$@" $SC $m $c --bank $B/math_v21_bank.jsonl --tag v21math $PARTS
}
for m in qwen3-4b qwen3-8b; do three $m rtn_w4; done
for c in bf16 tao_w8; do three phi-4-mini $c; done
three phi-4-mini tao_w4 --time=12:00:00
for c in gptq_w4 rtn_w4; do
  b=$(sub -p nsfq --gres=gpu:h100:1 --time=03:00:00 qjudge/exp2_static/jobs/simquant.sbatch --model phi-4-mini --condition $c)
  echo "build $c $b"
  three phi-4-mini $c --dependency=afterok:$b
done
