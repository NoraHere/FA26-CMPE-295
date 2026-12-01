#!/bin/bash
# GRPO addendum 2 (protocols/grpo-pilot-protocol-001.md): A more seeds, C Qwen3-8B judge, B tao_w8 + rtn_w4.
set -euo pipefail
cd ~/qjudge-295a/qjudge-code
A="--lr 1e-4 --max-steps 200 --final-partitions development locked --resume"
G="--gres=gpu:h100:1 --cpus-per-task=16 --mem=128G --time=14:00:00 --output=logs/grpo2_%j.log"
J=qjudge/exp10_grpo/jobs/grpo.sbatch
sub() { sbatch --parsable "$@"; }
echo "# A seeds 5-9, 4B judge"
for s in 5 6 7 8 9; do
  sub -p nsfq,gpuqs --job-name=qj_grpoA $G $J gold:$s bf16:$s --tag pilot $A
  sub -p nsfq,gpuqs --job-name=qj_grpoA $G $J gptq_w4:$s tao_w4:$s --tag pilot $A
done
sub -p nsfq,gpuqs --job-name=qj_grpoA $G $J gptaq_w4:5 gptaq_w4:6 --tag pilot $A
sub -p nsfq,gpuqs --job-name=qj_grpoA $G $J gptaq_w4:7 gptaq_w4:8 --tag pilot $A
sub -p nsfq,gpuqs --job-name=qj_grpoA $G $J gptaq_w4:9 --tag pilot $A
echo "# C Qwen3-8B judge, seeds 0-4 (94 GB cards only: two 8B judges per GPU)"
for s in 0 1 2 3 4; do
  sub -p nsfq --job-name=qj_grpoC $G $J bf16:$s tao_w4:$s --tag pilot8b --judge-model qwen3-8b $A
  sub -p nsfq --job-name=qj_grpoC $G $J gptq_w4:$s gptaq_w4:$s --tag pilot8b --judge-model qwen3-8b $A
done
echo "# B tao_w8 + rtn_w4, 4B judge, seeds 0-4"
for s in 0 1 2 3 4; do
  sub -p nsfq,gpuqs --job-name=qj_grpoB $G $J tao_w8:$s rtn_w4:$s --tag pilot $A
done
