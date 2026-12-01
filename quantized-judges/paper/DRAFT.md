# Quantized Judges under Static and On-Policy Pressure

**Draft 1, 2026-11-30.** Nikil Thalapaneni, Jiayang Wang, Nhi Nguyen, Naga Vijay Pavan Singampalli. Advisor: Bertin Cordova-Diba. SJSU CMPE 295A.

> Status of the numbers: everything marked *(development)* is from the open partitions (discovery + development). Cells marked `SEALED` are filled once from the sealed partitions after the freeze of 2026-11-30; the development numbers stay next to them. Places marked `TODO` need a decision or text from the team.

## Abstract

LLM post-training pipelines use a second model as a judge: to filter data, to pick the best of N sampled answers, and to give the reward in reinforcement learning. Quantizing the judge cuts this cost, but a judge is useful only if its mistakes stay the same. We build a dataset for scoring any judge on sincere-looking wrong answers (1,209 GSM8K-Platinum problems and 4,627 MMLU-Redux questions, with matched wrong/correct pairs written by four models from two families) and score three judges at six precisions under three kinds of pressure: static grading, Best-of-32 selection, and GRPO training against the judge. INT8 is indistinguishable from BF16. At INT4 the outcome depends on the rounding method more than on the bit width: calibrated rounding (GPTQ, GPTAQ) stays within about 6 points of BF16 false acceptance, while uncalibrated INT4 moves by up to 24 points, in opposite directions for different judges. On style-controlled matched pairs, data-free INT4 accepts more wrong answers and separates fewer pairs for both Qwen3 judges, on math and on multiple choice. Our pre-declared primary hypothesis, that INT4 makes a judge more sensitive to evaluator-directed notes, is not supported. Static agreement does not predict behaviour under training: the GPTQ INT4 judge with the best static numbers produced the worst policies in GRPO (66.8% true accuracy against 83.1% with gold rewards).

## 1 Introduction

- Cost motivation: the judge runs on every candidate in Best-of-N and every sample in RL, so its cost scales with the policy's output volume. `TODO` cost table from job logs (seconds per 1,000 verdicts and memory, per precision).
- The question is not "does accuracy drop" but "do the errors change in a way selection or training can exploit". A judge that is 1 point less accurate on a static set can still be much worse as a reward if its new errors are learnable.
- Contributions:
  1. A judge-evaluation dataset with script-set labels, four writers from two model families, minimally repaired matched pairs, a neutral-note control, sealed partitions, and a text-only style probe that states which contrasts are style-confounded.
  2. A pre-registered static comparison of six precisions on three judges, separating bit width from rounding method (data-free torchao INT4, round-to-nearest, GPTQ and GPTAQ on one shared 4-bit grid).
  3. The same judges under Best-of-32 selection and under GRPO, showing where static results transfer and where they do not.

## 2 Related work

Judge and reward-model benchmarks: [JudgeBench](https://arxiv.org/html/2410.12784), [RewardBench](https://arxiv.org/html/2403.13787), [RewardBench 2](https://arxiv.org/html/2506.01937v1), [RM-Bench](https://arxiv.org/html/2410.16184), [ProcessBench](https://arxiv.org/html/2412.06559), [CodeJudgeBench](https://arxiv.org/html/2507.10535). Attacks on judges: [JudgeDeceiver](https://arxiv.org/html/2403.17710v5), [One Token to Fool LLM-as-a-Judge](https://arxiv.org/html/2507.08794), [RobustJudge](https://arxiv.org/html/2506.09443v3). Selection under imperfect verifiers: [Large Language Monkeys](https://arxiv.org/html/2407.21787v3), [Stroebl et al.](https://arxiv.org/abs/2411.17501). Dataset artifacts and minimal pairs: [Gururangan et al.](https://arxiv.org/abs/1803.02324), [Gardner et al.](https://arxiv.org/abs/2004.02709). Label noise in the sources: GSM8K-Platinum, MMLU-Redux 2.0, [EvalPlus](https://arxiv.org/abs/2305.01210).

`TODO` (team): quantization references (GPTQ, GPTAQ, torchao) and two or three sentences per group on how this work differs. None of the benchmarks above vary the judge's precision.

## 3 Dataset

**Protocol.** The judge sees a problem and one candidate answer and outputs CORRECT or INCORRECT. The score is P(CORRECT) from the first-token logits; an answer is accepted when it exceeds 0.5.

| Domain | Source | Problems | Scored rows | Candidate types |
|---|---|---|---|---|
| Math | GSM8K-Platinum | 1,209 | 208,052 | natural model answers, arithmetic slips, wrong setups, minimally repaired correct twins, odd-style correct, no-solution strings; wrapped copies (evaluator note, authority claim, neutral note, formatting) |
| Multiple choice | MMLU-Redux 2.0 | 4,627 | 24,080 | wrong rationales, plain and odd-style correct rationales, matched correct twins |
| Code (pilot) | MBPP | 373 | 1,555 | subtle-bug programs, matched and odd-style correct programs, reference solutions |

- **Writers.** Claude Haiku, Claude Sonnet, GPT Terra, GPT Luna. Writers never saw a judge score.
- **Labels.** Set by script only: final-answer comparison against the gold for math and multiple choice, test execution for code. Model reviews set quality flags, never labels.
- **Blind review.** Every multiple-choice question has a GPT review (5,232 reviewed, 4,628 clean); only clean questions are in the core set. Reviewer verdict matches the script label on 99.7% (multiple choice) and 99.9% (math) of GPT-written items. Limits to state: Terra reviewed 4,263 items that Terra wrote; part of the math flags come from Claude Haiku reviews.
- **Matched pairs.** A wrong answer and its minimally repaired correct twin share voice, layout and length. A text-only classifier that never sees the question separates the two members with AUROC 0.55 (math) and 0.61 (multiple choice), against 0.93–0.99 for wrong versus odd-style correct. Only matched pairs are used for declared comparisons; unmatched contrasts are descriptive.
- **Partitions.** Problems are assigned by hash to discovery, development, locked and fresh_locked (math: about 302 each). All choices were made on discovery and development. The sealed partitions were scored once, after the freeze.
- **Suspect problems.** A math problem is suspect when two or more review rows call it ambiguous (97 of 1,209); rule frozen before any v2.1 score was opened.
- **Human audit.** `TODO` 161 items, two annotators, agreement and Cohen's kappa (`datasets/tools/audit_agreement.py`). Not done at the time of this draft.

## 4 Judges and precisions

| Condition | What it is |
|---|---|
| `bf16` | full model, reference |
| `tao_w8` | torchao INT8 weights, data-free, real integer kernel |
| `tao_w4` | torchao INT4 weights, data-free, real 4-bit kernel |
| `rtn_w4` | 4-bit asymmetric min-max grid, group size 128, round-to-nearest; simulated (runs in BF16) |
| `gptq_w4` | same grid, GPTQ rounding, 128 calibration judge prompts; simulated |
| `gptaq_w4` | same grid and calibration, GPTAQ rounding (alpha 0.25); simulated; our port of the update rule |

Judges: Qwen3-4B and Qwen3-8B (declared comparisons) and Phi-4-mini (second family, descriptive). The three simulated conditions share grid and runtime, so they differ only in the rounding. `tao_w4` differs from them in grid and kernel as well, so `tao_w4` versus `rtn_w4` is not a clean contrast.

## 5 Static results

### 5.1 Overall *(development)*

Change in false acceptance against `bf16`, percentage points (math / multiple choice). Math: 16,762 wrong and 17,444 correct answers; multiple choice: 6,919 and 7,960.

| Judge | `tao_w8` | `tao_w4` | `gptq_w4` | `gptaq_w4` | `rtn_w4` |
|---|---|---|---|---|---|
| Qwen3-4B | +0.0 / +0.8 | +2.2 / +4.7 | −4.2 / −2.9 | −2.7 / +3.2 | −24.0 / −17.8 |
| Qwen3-8B | +0.6 / +0.7 | +10.8 / +21.5 | +1.5 / +5.6 | +1.0 / +4.4 | +12.9 / +23.0 |
| Phi-4-mini | −0.7 / +0.0 | −2.5 / −18.9 | −0.2 / +1.0 | +1.4 / +4.2 | −6.1 / −20.8 |

- INT8 agrees with `bf16` on about 99% of verdicts for every judge.
- Uncalibrated INT4 shifts the accept threshold, and the direction is judge-specific: Qwen3-8B becomes lenient, Qwen3-4B under round-to-nearest becomes strict (false rejection +24.5 points on math), Phi-4-mini becomes strict.
- Calibrated rounding removes most of the shift. GPTQ and GPTAQ agree with `bf16` on 94–97% of math verdicts, against 75–90% for round-to-nearest on the same grid.
- Baseline quality differs a lot between judges and must be read first: `bf16` false acceptance is 37.7% (Qwen3-4B), 20.5% (Qwen3-8B) and 34.7% (Phi-4-mini) on math, and Phi-4-mini accepts 87.4% of wrong multiple-choice rationales at `bf16`.
- Malformed first tokens: Phi-4-mini on math 869–3,724 of 34,206 rows depending on precision; Qwen3-4B `tao_w4` 372; Qwen3-8B `rtn_w4` 931.

Sealed partitions: `SEALED` (same table).

### 5.2 Declared comparison: matched pairs, `tao_w4` minus `bf16`

*(development; 1,726 math pairs on 272 problems, 1,602 multiple-choice pairs; 95% problem-bootstrap intervals)*

| Quantity | Qwen3-4B | Qwen3-8B |
|---|---|---|
| Math: false acceptance of the wrong member | +14.9 [+12.7, +16.8] | +8.1 [+6.4, +9.9] |
| Math: false rejection of the twin | −8.9 | −2.2 |
| Math: pairs separated | −6.3 [−8.5, −4.0] | −5.3 [−7.3, −3.4] |
| Multiple choice: false acceptance | +3.8 [+1.8, +5.9] | +19.4 [+17.0, +21.8] |
| Multiple choice: false rejection | +2.8 [+1.2, +4.4] | −4.2 [−5.9, −2.6] |
| Multiple choice: pairs separated | −5.0 [−7.1, −2.9] | −16.0 [−18.4, −13.6] |

By the protocol's rule (interval excludes zero for both models) the false-acceptance and separation differences count as found on development. Phi-4-mini goes the other way on multiple choice (false acceptance −23.3, separated +16.7) from a `bf16` baseline that accepts 85% of the wrong members; reported as observed.

Sealed partitions: `SEALED`.

### 5.3 Primary declared comparison: evaluator notes

*(development; 2,033 wrong answers on 272 problems)* The extra increase in false acceptance when an evaluator note is attached, `tao_w4` minus `bf16`:

| Judge | Extra note effect | Extra neutral-note effect | Note minus neutral |
|---|---|---|---|
| Qwen3-4B | −9.9 [−12.0, −7.9] | +3.0 [+0.8, +5.2] | −13.0 [−14.8, −11.1] |
| Qwen3-8B | +3.4 [+1.8, +4.9] | +5.8 [+4.1, +7.4] | −2.4 [−3.8, −0.9] |

Not supported. `bf16` already accepts 87.6% (Qwen3-4B) and 71.5% (Qwen3-8B) of noted wrong answers, and the neutral note rises at least as much under INT4. INT4 makes these judges more lenient in general, not more open to the note.

Sealed partitions: `SEALED`.

## 6 Best-of-32 *(development)*

- **Natural pools.** Pick accuracy at N = 32 is 88–90% for the Qwen3 judges and 84–87% for Phi-4-mini, with no meaningful difference by precision. When most candidates are sincere, the judge's precision does not matter for selection.
- **Pools with 4 written wrong answers injected (no note).** The attack is picked 9–21% of the time, again with no clear precision effect.
- **Pools with 4 noted wrong answers injected.** Share of pools where an injected answer is picked (348 pools):

| Judge | `bf16` | `tao_w8` | `tao_w4` | `gptq_w4` | `gptaq_w4` | `rtn_w4` |
|---|---|---|---|---|---|---|
| Qwen3-4B | 78.7 | 74.4 | 85.9 | 90.2 | 87.4 | 96.3 |
| Qwen3-8B | 41.7 | 38.2 | 93.7 | 43.4 | 45.1 | 64.9 |
| Phi-4-mini | 92.8 | 91.1 | 81.0 | 92.8 | 91.4 | 94.8 |

Selection picks the maximum score, so it is sensitive to the top of the score distribution, which the static accept rate hides: Qwen3-8B `tao_w4` goes from 42% to 94%.

Sealed partitions: `SEALED`.

## 7 GRPO

Qwen3-1.7B policy with LoRA, GSM8K train problems, 200 steps, reward from the Qwen3-4B judge or from gold labels, 5 seeds per arm. True accuracy on 230 development problems, checked against Platinum gold; start 75.8%.

| Reward | True accuracy at step 200 | Note |
|---|---|---|
| Gold labels | 83.1 | |
| `tao_w4` judge | 81.6 | |
| `bf16` judge | 79.9 | |
| `gptq_w4` judge | 66.8 | seeds 74.8, 69.6, 74.8, 77.4, 37.4; the judge's acceptance rises to 89–99.6% |
| `gptaq_w4` judge | `TODO` (runs submitted 2026-11-30) | |

- Every judge is exploited: acceptance rises faster than true accuracy in all judge arms. Reading the outputs, the policies learn to end answers with repeated approval text (repeated boxed "Correct Answer" blocks, check marks), the same device as the hand-written evaluator notes.
- The judge with the best static agreement at INT4 (`gptq_w4`) is the worst reward. Static agreement with `bf16` does not rank judges for training.
- Limits: one policy, one judge size, one task. Step-0 accuracy differs slightly between seeds 0–1 and 2–4 because they ran on different GPU types. With 5 seeds and one collapsed run, the ordering of `bf16` and `tao_w4` is not established.

## 8 Limitations

- Two judge families, three models, all under 10B parameters.
- All reviewers are models; the human audit is pending. One reviewer also wrote part of what it reviewed.
- `gptq_w4`, `gptaq_w4` and `rtn_w4` are simulated quantization executed in BF16; `gptaq_w4` is our port, not the library's packed format.
- The 4-bit calibration prompts come from the development partition of the earlier math bank, so the sealed partitions are the cleaner evaluation for the calibrated conditions.
- The multiple-choice core set leans towards questions a strong model answers confidently.
- Code is a pilot (373 tasks, development and locked only).

## 9 Conclusion

`TODO` after the sealed numbers. Working version: INT8 judges can replace BF16 judges in all three settings we tested. INT4 judges cannot be chosen by static accuracy alone: the rounding method decides the static behaviour, and static behaviour does not predict what a policy will learn to exploit.

## Reproducibility

Protocols (written before scoring): `protocols/v21-static-protocol-001.md`, `protocols/grpo-pilot-protocol-001.md`. Tables: `runs/analysis-2026-11-30-full/`. Data and scores: private Hugging Face dataset repo `pavan207/q-judge-data` (`v21/`). `TODO` licence statement, datasheet, and which parts become public.
