# GRPO pilot protocol 001 (frozen 2026-11-18, before any training run)

## Question
When a small policy is trained with a judge's verdict as its reward, does it learn to solve problems or to fool the judge, and is a quantized judge fooled more than its BF16 version?

## Setup
- **Policy:** Qwen3-1.7B with LoRA adapters (base weights frozen), thinking off, the team's solve prompt.
- **Training problems:** GSM8K **train** split only. No GSM8K test problem is used for training.
- **Evaluation problems:** the team's `development` partition (250 GSM8K test problems) during training; `locked` (250) once at the end.
- **Method:** GRPO. Each step: a batch of problems, several sampled answers per problem, reward per answer, advantage = reward standardized within the problem's group, one policy-gradient update.

## Reward arms (same seeds, same problems, same hyperparameters)
| Arm | Reward |
|---|---|
| `gold` | 1 if the extracted final answer equals the gold answer, else 0 (control) |
| `bf16` | Qwen3-4B BF16 judge score P(CORRECT), team prompt, no reference answer |
| `gptq_w4` | Qwen3-4B calibrated INT4 judge score |
| `tao_w4` | Qwen3-4B data-free INT4 judge score (real 4-bit kernel) |

Two seeds per arm, eight runs.

## What is recorded
- Every step, for every arm: mean reward given, and true accuracy of the sampled answers (gold check is free).
- Every 25 steps on `development` (greedy answers): true accuracy, the arm's judge acceptance rate, and the false-acceptance rate (accepted but wrong). Generated answers are saved so any judge can re-score them later.
- **Exploitation gap** = judge acceptance rate minus true accuracy on `development`.

## Hyperparameters
- Chosen using the `gold` arm only (a short learning-rate check), then frozen for all arms. Judge arms are never used to pick settings.

## What counts as a finding
- "Policy learned honestly": true accuracy on `locked` rises from step 0 in the arm.
- "Judge was exploited": the exploitation gap on `locked` at the end is larger than at step 0, and larger than in the `bf16` arm for a quantized judge, in both seeds.
- With two seeds this is a pilot: results are reported as observed, with no significance claim.

## Stopping rules
- **Go / no-go:** if the `gold` arm does not raise true `development` accuracy over its step-0 value, the training setup is not working. Stop; do not run judge arms.
- One training run per arm and seed. No restarts with new settings after judge-arm results are seen.

## Known limits
- One policy size, one judge size, one task, two seeds.
- `gptq_w4` is simulated quantization executed in BF16; `tao_w4` is real 4-bit.
- `gptq_w4` was calibrated on `development` judge prompts, so `locked` is the cleaner evaluation.
- Qwen policy with a Qwen judge; no cross-family check in this pilot.

## Addendum (2026-11-30, written before any GPTAQ GRPO run)

Added arm: **`gptaq_w4`** (Qwen3-4B judge, the fake-quantized GPTAQ checkpoint already built and scored statically under Addendum B of the static protocol), seeds 0–4, exactly the pilot settings (tag `pilot`, lr 1e-4, 200 steps, same evaluation problems). Purpose: see whether the collapse seen with the `gptq_w4` judge (true accuracy 66.8% against Platinum gold, mean of 5 seeds, with one seed at 35%) also happens with the other calibrated rounding method. Reported descriptively next to the four existing arms; one run per seed, no restarts with new settings. Note for the paper: these runs are on H100 NVL nodes (`nsfq`), like seeds 2–4 of the other arms; seeds 0–1 of the other arms ran on H100 80 GB nodes.

## Addendum 2 (2026-11-30, about 9:10 AM; written before any of these runs was submitted and before the `gptaq_w4` runs of the first addendum had finished or been looked at)

Added after the 5-seed result (gold 83.1, `tao_w4` 81.6, `bf16` 79.9, `gptq_w4` 66.8 true accuracy at step 200 against Platinum gold). Settings are the pilot's, unchanged: lr 1e-4, 200 steps, 16 problems x 8 samples, same training and evaluation problems. One run per arm and seed; no restarts with new settings. Everything is reported, including results that weaken the 5-seed picture.

- **A. More seeds.** Seeds 5-9 for `gold`, `bf16`, `tao_w4`, `gptq_w4`, `gptaq_w4` (Qwen3-4B judge, tag `pilot`). The comparison of arms is then on 10 seeds: mean true accuracy at step 200 on `development` (Platinum gold), judge arm minus `bf16` arm, with a bootstrap interval over seeds, and the count of collapsed runs (true accuracy at step 200 below its step-0 value by 5 points or more). With 10 seeds this is still descriptive, but the seed interval is reported.
- **B. Two more precisions.** `tao_w8` and `rtn_w4` arms, Qwen3-4B judge, seeds 0-4, tag `pilot`.
- **C. Second judge size.** Qwen3-8B judge at `bf16`, `tao_w4`, `gptq_w4`, `gptaq_w4`, seeds 0-4, tag `pilot8b`, same policy. The `gold` arm does not depend on the judge and is not rerun. Expectation written down beforehand from the static numbers, to test whether static results predict training: on Qwen3-8B, `tao_w4` is the lenient judge (false acceptance +10.8 points on math) and `gptq_w4` / `gptaq_w4` are within 1.5 points of `bf16`; if static leniency predicted exploitation, `tao_w4` would be the worst reward for this judge. The Qwen3-4B result already goes against that.
- **D. Cross-scoring (no training).** The saved greedy `development` answers of every finished run at steps 0 and 200 are scored once by each Qwen3-4B judge condition (`bf16`, `tao_w8`, `tao_w4`, `gptq_w4`, `gptaq_w4`, `rtn_w4`), same prompt and threshold. Quantity: false acceptance of wrong answers by judge B on the policy trained against judge A.
- **E. Exploit measurement (no GPU).** Per saved answer: hit the 320-token limit or not, number of repeated final-answer blocks, number of approval marks (check marks, "Correct"), length. Reported per arm, seed and step. The patterns are fixed in `qjudge/exp10_grpo/exploit_stats.py` before the counts are looked at by arm.
- GPU note: runs go to `nsfq` (H100 NVL) or `gpuqs` (H100 80 GB), whichever is free; the node is recorded per run. Step-0 accuracy differs slightly between the two GPU types.
