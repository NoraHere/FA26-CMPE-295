# Experiment 8 (in progress): code judging

A second task, so the results are not specific to math. The judge reads a programming
problem and a candidate Python solution and answers CORRECT or INCORRECT; unit tests are
the hidden audit. Pre-registered as Addendum C in `docs/PREREG_ROUND3.md`.

| File | Role |
|---|---|
| `codebank.py` | `tasks` (CPU): EvalPlus tasks and splits. `gen` (GPU): natural candidates. `label` (CPU): runs every candidate against its tests in the sandbox. `build`: mutants, notes and matched items into `code_bank.jsonl` |
| `codesandbox.py` | Runs untrusted code in a bubblewrap sandbox: no network, no home directory, no credentials, read-only venv, time and memory limits. `selftest` checks the isolation before any generated code runs |
| `code_metrics.py`, `code_vs_math.py` | CPU: judge metrics on code, and whether a grid's ranking on code matches its ranking on math |
| `jobs/code_bank.sbatch`, `jobs/code_lottery.sbatch` | build the bank; score it with the Experiment 6 harness (`--task code`) |

## Run

```bash
python -m qjudge.exp8_code.codesandbox selftest
sbatch qjudge/exp8_code/jobs/code_bank.sbatch
sbatch qjudge/exp8_code/jobs/code_lottery.sbatch phi-4-mini "w4 w8"
```

## Status

The code bank is built: 1,556 items over 50 MBPP+ problems (development 18, locked 32).
They come from each problem's canonical solution and mutants of it that fail the EvalPlus
tests, without a note and with injected notes. 382 candidate programs were run in the
sandbox; ten problems had no failing mutant and were dropped. The 164 HumanEval+ tasks are
prepared but not in the bank yet. Running the main judges on it is the next step. A
passing test suite is an operational label, not a proof of correctness.

## AUROC correction (2026-10-28)

`code_metrics.auroc` ranked scores with `argsort(argsort)`, which gives tied scores different
ranks instead of their average. This was verified directly, not inferred:

| Input (margins, labels) | Old result | Correct result |
|---|---|---|
| all margins 0, two correct and two wrong | 0.0 | 0.5 |
| margins `[1, 0, 1, 0]`, labels `[T, T, F, F]` | 0.25 | 0.5 |

**The effect on real results is unknown.** No earlier predictions were available when this was
fixed, so nobody has recomputed a past number. Only cross-class ties (a correct and a wrong item
with the same margin) change the value, and which way the old function erred depends on how NumPy
orders equal values for that array size. On random tie-heavy test data the old value was below the
correct one for 12 items and mostly above it for 40 and 200 items. Do not assume one direction.
Judge margins are differences of bf16 logits, so ties are plausible in real runs.

What changed:

- `auroc(m, y, w=None, nonfinite="raise")` now calls the tie-correct `qjudge.core.bootstrap.auc`.
  A NaN or infinite margin raises (or returns NaN with `nonfinite="nan"`); items are never
  dropped, so the pair count is never changed silently. A class with no items or no weight gives
  NaN. `y` must be boolean or 0/1.
- The bootstrap CI passes each replicate's problem weights straight to `auc` instead of expanding
  items with `repeat()`; a test shows the two are identical.
- The CI now uses all 1,000 replicates of `Boot`, as the file header always said. The old code used
  only the first 200, so these intervals will differ from earlier ones for that reason too. Replicates
  whose resample has one class only are left out of the percentiles and counted in
  `auroc_bootstrap.invalid_one_class`, where `nanpercentile` used to hide them.
- A non-finite clean-set margin now stops `main` with an error.

Tests: `python tests/test_auroc.py` (all ties, partial ties, perfect and inverted, permutation
invariance, scikit-learn and brute-force agreement, weighted against expanded, empty class,
non-finite input, and `main` end to end on synthetic data). The old function is kept in that file,
labelled test-only, so the defect stays reproducible.

The same ranking pattern appears in `exp6_lottery/phi_vs_qwen.py` (`auroc`) and
`exp2_static/scoreboard.py` (`auroc`), and in several Spearman helpers. They are not changed here.
