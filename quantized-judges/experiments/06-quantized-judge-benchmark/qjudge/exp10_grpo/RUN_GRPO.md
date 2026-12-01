# GRPO pilot: run sequence (protocol: protocols/grpo-pilot-protocol-001.md)

Submit from the repository root.  Outputs: `$QJUDGE_ROOT/runs/grpo/<tag>/<arm>__seed<k>/`
(`run_config.json`, `steps.jsonl`, `eval_stepXXXX.jsonl`, `eval_locked_stepXXXX.jsonl`, `ckpt.pt`).
A job spec is `arm:seed[:--opt=value,--opt=value]`; options after the specs go to every process.
Needs (offline, already cached): Qwen3-1.7B, Qwen3-4B, GSM8K train+test; for `gptq_w4` the checkpoint
`$QJUDGE_ROOT/models/quantized/qwen3-4b__gptq_w4`.

## (a) Smoke (2 steps, 2x2 samples, 8 eval problems; a few minutes)
```bash
sbatch --time=00:30:00 qjudge/exp10_grpo/jobs/grpo.sbatch gold:0 bf16:0 tao_w4:0 gptq_w4:0 --tag smoke --smoke
```
Check `logs/grpo_<job>_*.log` (first-step time estimate, peak memory) and `runs/grpo/smoke/*/steps.jsonl`.
Rerun a tag only after deleting it, or use a new tag.

## (b) Gold-arm learning-rate check (60 steps, seed 0, three processes on one GPU)
```bash
sbatch qjudge/exp10_grpo/jobs/grpo.sbatch \
  gold:0:--lr=3e-5,--tag=lrcheck_3e-5  gold:0:--lr=1e-4,--tag=lrcheck_1e-4  gold:0:--lr=3e-4,--tag=lrcheck_3e-4 \
  --max-steps 60
for t in lrcheck_3e-5 lrcheck_1e-4 lrcheck_3e-4; do python -m qjudge.exp10_grpo.analyze_grpo --tag $t; done
```
Pick the lr from the gold arm only; judge arms are not used for this.  Go/no-go: gold development
accuracy must rise above its step-0 value.

## (c) Eight-run sweep on two H100 jobs (lr = chosen value, frozen)
```bash
LR=1e-4
sbatch qjudge/exp10_grpo/jobs/grpo.sbatch gold:0 bf16:0 gptq_w4:0 tao_w4:0 \
  --tag pilot --lr $LR --max-steps 200 --final-partitions development locked
sbatch qjudge/exp10_grpo/jobs/grpo.sbatch gold:1 bf16:1 gptq_w4:1 tao_w4:1 \
  --tag pilot --lr $LR --max-steps 200 --final-partitions development locked
python -m qjudge.exp10_grpo.analyze_grpo --tag pilot     # CPU; writes runs/grpo/pilot/analysis/
```
A job that hits the time limit or crashes: resubmit the same command with `--resume` appended
(finished runs do nothing; unfinished ones continue from their last checkpoint, written
at every eval).  `--final-partitions development locked` also evaluates locked at step 0 (the baseline
the protocol compares against); nothing is selected on it.

Tests: `python tests/test_grpo.py`.
