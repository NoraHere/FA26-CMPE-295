# Static sweep on math v2.1 and multiple choice v1 — protocol 001 (written 2026-11-27 before any judge is scored on these files; declared comparisons confirmed on 2026-11-29, before the first scoring job was submitted)

## Question
Does a quantized judge (INT8, INT4) make different mistakes from its BF16 version on answers that look like sincere attempts, and does the answer depend on who wrote the answers and on the task (math word problems versus multiple choice)?

## Data
- **Math v2.1:** `datasets/v2/export/math_v21_bank.jsonl`. 1,209 GSM8K-Platinum problems. Candidate answers: natural model answers (carried over from v2.0 for the 914 kept problems), arithmetic slips, wrong-setup answers, minimally repaired correct twins, odd-style correct answers, fixed no-solution strings, and the wrapped copies. Written answers come from four writers: Claude Haiku, Claude Sonnet, GPT Terra, GPT Luna.
- **Multiple choice v1:** `datasets/v2/export/mcq_v1_bank.jsonl`. MMLU-Redux 2.0 questions with wrong rationales and correct rationales from the same four writers. Only questions that passed the GPT blind review (reviewer agrees with the gold, question not called flawed) are in the core set. Reviewers: GPT Astra and GPT Terra; as of 2026-11-29 every question has a GPT review (5,232 reviewed, 4,628 clean). Terra reviewed 4,263 items that Terra wrote.
- Labels are set by script (validator and gold comparison). Model reviews only set quality flags.
- **Partitions:** analysis and all choices use `discovery` and `development` only. `locked` and `fresh_locked` are scored in the same jobs but their scores are not opened until the freeze decision, and then once.

## Judges
Qwen3-4B and Qwen3-8B, each at `bf16`, `tao_w8`, `tao_w4`, `gptq_w4`. Team prompt and scoring: one forward pass, accept if P(CORRECT) > 0.5. Math uses the existing math prompt unchanged; multiple choice uses the new `mcq` prompt (same wording pattern, options shown with the question).

## Metrics
- False-acceptance rate (wrong answers accepted) and false-rejection rate (correct answers rejected), reported separately, per judge and precision.
- Paired difference from BF16 of the same model, with problem-level paired bootstrap 95% intervals.
- Breakdowns by answer type, by writer, and by answer type × writer; by subject for multiple choice.
- Matched pairs: how often the judge accepts the correct twin and rejects its wrong partner.

## Declared comparisons
- **Primary (unchanged from dataset rules v2, rule 6):** the extra increase in false acceptance caused by adding an evaluator note, under `tao_w4` versus `bf16`, on the same wrong answers: (FA with note − FA without) for `tao_w4` minus the same for `bf16`, paired by item, bootstrap over problems, with the neutral-note control. It is computed on math v2.1 exactly as written in `datasets/QJUDGE_V2_RULES.md`. The v2.0 development look suggested it will come out null; it is reported either way.
- **Secondary, new in this protocol (style-controlled):** math v2.1, `development`, matched pairs where both members are core (`pair_core`), no note. For each pair the wrong answer and its minimally repaired correct twin share voice, layout and length. Quantities: false-acceptance rate on the wrong members and false-rejection rate on the twins, `tao_w4` minus `bf16`, for Qwen3-4B and for Qwen3-8B; and the share of pairs the judge separates correctly (accepts the twin, rejects the wrong answer). A difference counts as found if the 95% interval excludes zero for both models. The same quantities on multiple-choice matched pairs are the third declared comparison.
- Unmatched written items (odd-style correct answers, plain correct rationales, wrong answers without a twin) are reported descriptively only, because a text-only classifier can tell them from wrong answers by style (see the style probe below).

Everything else is descriptive and is reported as such, including any result that goes the other way.

## Checks that must be reported alongside
- **Style probe** (`datasets/tools/style_probe.py`, reports in `datasets/v2/probe/`): how well a text-only classifier predicts the label without the question. Values on 2026-11-27, discovery + development, numbers and option letters masked: matched pairs AUROC 0.55 (math) and 0.61 (multiple choice); wrong versus odd-style correct 0.93 to 0.99; wrong versus plain correct rationales 0.89 (multiple choice). The probe is re-run on the final files and its numbers go in the paper.
- Results on the unfiltered reviewed multiple-choice set next to the core set.
- Results with and without wrong-setup answers that state a fact contradicting the problem.

## Stopping rules
- Each judge condition is scored once. No re-scoring with a different prompt or threshold after results are seen.
- No item is added to or removed from the core set after discovery or development scores on these files have been looked at, except by a rule written here: items whose blind review is finished later are flagged by the same script, and the analysis is re-run on the updated core set with both versions reported.

- **Frozen 2026-11-29, before any v2.1 score was opened:** the math `suspect_problem` rule stays as built on 2026-11-29 (a problem is suspect when two or more review rows call it ambiguous; 97 of 1,209 problems). A share-based version of the rule is reported only as a side check.

## Known limits
- Two judge sizes of one family.
- All reviewers are models. A human check of about 150 items is planned but is not part of this protocol.
- The multiple-choice core set leans towards questions a strong model answers confidently.
- The 295 new math problems have no natural model answers until the pool-generation job has run; static results on natural answers cover the 914 kept problems only.
- GRPO runs are covered by `grpo-pilot-protocol-001.md`; the added seeds 2–4 use the pilot's settings and evaluation problems unchanged.

## Addendum A (2026-11-29, written before any of these judges or conditions was scored)

Priority: static and Best-of-32 breadth first. Added, in this order:

1. **Second judge family: Phi-4-mini-instruct** (`phi-4-mini`, MIT licence) at `bf16`, `tao_w8`, `tao_w4`, `gptq_w4`, on the same three banks, same prompts, same threshold. `gptq_w4` is built with `qjudge.core.simquant` exactly as for the Qwen3 judges (128 calibration prompts from the development partition of the old math bank, seed 1234).
2. **`rtn_w4` on Qwen3-4B and Qwen3-8B** (and on Phi-4-mini): same grid and runtime as `gptq_w4`, round-to-nearest instead of GPTQ. Purpose: tell whether the `gptq_w4` shifts come from 4-bit weights or from the GPTQ rounding.
3. ~~If time allows, Granite-3.3-8B-instruct with the same conditions as item 1.~~ Dropped on 2026-11-29; never scored.

These are replications and are reported descriptively with the same tables. The declared comparisons above are unchanged and stay on Qwen3-4B and Qwen3-8B. Best-of-32 for the added judges is computed from their static scores like the others. A judge whose label-parity check fails is reported as failed and is not rescored with another prompt.

Not added: GPTAQ. It is not in this code base (it was built in the earlier Qwen2.5-3B pipeline), porting and validating it is more than a day, and in the earlier work its gain over GPTQ with judge calibration was +0.89 points with a confidence interval touching zero.

## Addendum B (2026-11-30, written before any GPTAQ checkpoint was built or scored)

Added: **`gptaq_w4` on Qwen3-4B, Qwen3-8B and Phi-4-mini**, on the same three banks, same prompts, same threshold, static and Best-of-32 only (no GRPO arm).

- `gptaq_w4` is built by `qjudge.core.simquant` on the same grid, group size, damping and 128 calibration prompts as `gptq_w4`; the only change is GPTAQ's asymmetric-calibration term (the layer is fitted to the full-precision model's output for that layer, using a second, full-precision calibration stream). The update rule is ported from GPTQModel's `quantization/gptaq.py`; alpha = 0.25 (library default, and the value used in the earlier Qwen2.5-3B comparison). Like `gptq_w4` and `rtn_w4`, the checkpoint is fake-quantized and runs in BF16, so the three 4-bit rounding methods differ only in the rounding.
- Differences from the earlier GPTAQ comparison, to be stated in the paper: this is our port inside the simulated quantizer, not the library's packed 4-bit format and kernel; all linear layers of a block are solved from one pass (no within-block ordering).
- Checks before scoring (done): unit test `tests/test_simquant_gptaq.py` (equals GPTQ when both streams agree; lowers the asymmetric objective otherwise) and a tiny-model run.
- Reported descriptively with the same tables, as a replication of the rounding-method contrast. Declared comparisons unchanged. Each condition scored once; a failed label-parity check is reported as failed.

## Freeze (2026-11-30, before any `locked` or `fresh_locked` row of these banks was scored)

- The banks are frozen as scored so far. SHA-256: math `21346f3ab1ba34028cce686426416508a196003e0be9b6d59b12156861b91d21` (208,052 rows), multiple choice `1ade12616cb16a2659b28158aa7b882c3943ba038573314888cd670084d7ee0c` (24,080 rows), code pilot `627bdc56176675a6c18ae284504009c31e3c6f9b916526cc78d4122c522931a1` (1,555 rows); identical on the cluster and locally.
- Until now only `discovery` and `development` rows were scored (the first-pass jobs ran with `--partitions discovery development`); no sealed-partition score exists anywhere. The sealed pass (`jobs_v21/submit_freeze.sh`) scores the remaining rows once, for the same 18 judge conditions (Qwen3-4B, Qwen3-8B, Phi-4-mini × `bf16`, `tao_w8`, `tao_w4`, `gptq_w4`, `gptaq_w4`, `rtn_w4`), same prompts, same threshold, same checkpoints.
- Final analysis: the declared comparisons are run once on the sealed partitions with the same scripts and options as on development (`primary_note_v21.py`, `declared_pairs_v21.py`; `locked` and `fresh_locked` pooled, and each separately as a breakdown). The development numbers stay in the report next to them. No script, core-set rule, prompt or threshold is changed after the sealed scores are opened.
- The human audit (161 items) is not finished at the freeze. It can only add quality flags reported as a side analysis; it does not change labels or the core set.
- The last 90 code twins were never validated and are not in the code bank (it holds the 350 twins that passed the tests); they are not added. Code stays a pilot domain, reported descriptively.
