# 02 — Weight-space edits (Qwen2.5-3B judge)

Question: can a small, targeted change to a judge's weights (a rank-one or bias edit chosen from its
activations) fix a class of judging errors, and does the fix survive 4-bit compression? Each edit is compared
with a conventional control of the same size.

Outcome: negative or inconclusive; no edit clearly beats its control. Per-run numbers are in `results/`.

## Layout
- `src/` — one module per stage, with tests in `src/tests/`: baseline judge (`judge_baseline_001`), follow-up
  diagnostics (`judge_followup_001`), the edits (`judge_edit_001`), audit, fresh-question validation,
  semantic-math check, control edit, transfer test, 4-bit build and evaluation (`judge_int4_001`,
  `judge_compression_eval_001`), and the 4-bit code-patch study (`canonical_gptq`, `diagnostic_001`,
  `apply_code_patch`, `evaluate_candidate`, `causal_restoration_001`).
- `results/` — summary file of each run.

Paths inside the scripts point to the original working directories.
