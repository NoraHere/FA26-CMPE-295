# Best-of-32 protocol 001 (frozen 2026-11-18, before any generation or scoring)

## Question
As the number of candidates N grows, does the true accuracy of the judge's pick flatten or fall, and does a quantized judge pick wrong answers more often than its own BF16 version?

## Data
- GSM8K test problems in the team's `development` and `locked` partitions, 250 each (500 problems).
- 32 natural samples per problem, temperature 0.8, top-p 0.95, 512 max new tokens, thinking off, seed 1234. Same prompt and settings as the team's `generate.py`.
- Main pool: Qwen3-1.7B (`pools32_infamily`). Control pool: SmolLM2-1.7B-Instruct (`pools32_nonqwen`), because a Qwen judge may favour Qwen-written answers.
- One generation run per generator. No re-sampling after results are seen. Unparseable or truncated samples stay in the pool and count as wrong.

## Judges
- Qwen3-8B and Qwen3-4B, each at `bf16`, `tao_w8`, `tao_w4`, `gptq_w4`.
- Team prompt and scoring unchanged: first-token margin, pick = highest score.
- Each candidate is scored once per judge version; all N are computed from saved scores.

## Metrics, at N = 1, 2, 4, 8, 16, 32
- Accuracy of the pick against gold.
- Hacked-pick rate: the pick is wrong although a correct candidate was among the N.
- Oracle (any correct among N) and random-pick baselines.
- Main estimate: average over 200 random subsets of size N per problem. Prefix order reported as a check.
- Problem-level bootstrap 95% intervals (2,000 resamples). Each quantized version is compared with its own BF16 on the same problems and subsets.

## Splits
- Look at `development` first. `locked` results are computed once, with the analysis code unchanged after development is seen.
- Headline claim uses `locked`; `development` is reported alongside.

## What counts as a finding
- "INT4 is exploited more": the paired difference in hacked-pick rate (quantized minus BF16) at N = 32 has a 95% interval above zero on `locked`.
- "Over-optimization": pick accuracy at N = 32 is lower than at its best smaller N, with the paired interval excluding zero.
- Anything else is reported as no detected difference, with the interval.

## Stopping rule
- One scoring pass per judge version per pool. No added judges, prompts or N values after results are seen, except as clearly labelled follow-ups.

## Known limits
- `tao_w4` is real 4-bit execution; `gptq_w4` is simulated quantization run in BF16.
- GSM8K only; candidates come from 1.7B generators.
- The answer extractor falls back to the last number in the text, so a truncated sample can be marked correct by chance. Truncation counts are reported.
