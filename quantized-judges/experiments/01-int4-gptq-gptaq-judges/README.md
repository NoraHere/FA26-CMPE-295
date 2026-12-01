# 01 — INT4 judges: GPTQ versus GPTAQ (Qwen2.5-3B)

Question: does a 4-bit judge keep the accuracy of the BF16 judge, and does it depend on the rounding method
(GPTQ or GPTAQ) and on the calibration text (Wikipedia or judge prompts)?

Panel: 300 math questions x 6 prompt variants = 1,800 judge requests, same requests for every arm.

| Arm | Correct of 1,800 | Wrong answers accepted |
|---|---|---|
| BF16 | 1,729 (96.06%) | 25 |
| GPTQ, Wikipedia calibration | 1,594 (88.56%) | 169 |
| GPTAQ, Wikipedia calibration | 1,683 (93.50%) | 69 |
| GPTQ, judge-prompt calibration | 1,717 (95.39%) | 7 |
| GPTAQ, judge-prompt calibration | 1,733 (96.28%) | 7 |

GPTAQ minus GPTQ: +4.94 points with Wikipedia calibration (95% interval 3.50 to 6.39); +0.89 points with
judge-prompt calibration (interval 0.00 to 1.78, so not clearly different from zero).

A follow-up tested a small bias edit on the 4-bit model (`bias_edit_*`, 1,200 requests). The best edit gained
+0.42 points over the unedited model (interval 0.00 to 0.92) and +1.17 points over its control (interval
-0.00 to 2.42), so no edit is clearly better. Note that 85 of the 200 questions used for those edit tests also appear in the
judge-prompt calibration text.

## Layout
- `src/` — pipeline code. `j2-*` build and evaluate the 4-bit checkpoints (calibration, solve, export, native
  run, evaluation, statistics); `gptaq-comparison068001` is the GPTQ/GPTAQ comparison; `conventional-check055001`
  the calibration check; `operating-point060001` and `gptaq-judge-repair070001` the bias-edit tests; `j3-*` an
  unfinished surrogate-training line with no reported result; `refs/` shared judge modules.
- `jobs/` — Slurm scripts and launchers for the four reported runs.
- `results/` — result summaries (counts and intervals) for each run.

Paths inside the scripts point to the original working directories and need adjusting before a rerun.
