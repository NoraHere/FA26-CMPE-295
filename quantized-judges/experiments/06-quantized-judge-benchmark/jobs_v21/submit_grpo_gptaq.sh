#!/bin/bash
# GRPO addendum (protocols/grpo-pilot-protocol-001.md): gptaq_w4 judge arm, seeds 0-4, pilot settings.
set -euo pipefail
cd ~/qjudge-295a/qjudge-code
A="--tag pilot --lr 1e-4 --max-steps 200 --final-partitions development locked --resume"
G="-p nsfq --gres=gpu:h100:1 --cpus-per-task=16 --mem=128G --time=12:00:00 --job-name=qj_grpoaq --output=logs/grpoaq_%j.log"
sbatch --parsable $G qjudge/exp10_grpo/jobs/grpo.sbatch gptaq_w4:0 gptaq_w4:1 $A
sbatch --parsable $G qjudge/exp10_grpo/jobs/grpo.sbatch gptaq_w4:2 gptaq_w4:3 $A
sbatch --parsable $G qjudge/exp10_grpo/jobs/grpo.sbatch gptaq_w4:4 $A
