# Experiment 7: fixing the rounding lottery

Can the lottery from Experiment 6 be removed without giving up 4-bit memory? Each fix was
pre-registered as an addendum in `docs/PREREG_ROUND3.md` and tested on the same 16 grids
in three families (Qwen3-8B, Phi-4-mini, Granite-3.3-8B). A fix counts as working only if,
in all three, it at least halves the spread, leaves no lottery (SD below 1 logit) and
keeps accuracy within one point.

| File | Role |
|---|---|
| `neutral.py` | **Margin-neutral rounding** (ours, Addendum N) |
| `steer.py` | **Steered rounding** (ours, Addendum T, in progress) |
| `mixedprec.py` | GPU: per-module sensitivity; picks the weights kept at INT8 (Addendum M) |
| `rounding_spread.py` | CPU: Hadamard-rotated and GPTQ-style rounding on the same grids (Addendum R) |
| `mixed_spread.py`, `stage3_spread.py` | CPU: mixed precision alone and with GPTQ-style rounding (Addenda M, S) |
| `neutral_spread.py`, `steer_spread.py`, `steer_wordings.py` | CPU: analyses for margin-neutral and steered rounding (Addenda N, T, T2) |
| `jobs/rounding_lottery.sbatch`, `jobs/mixed_lottery.sbatch`, `jobs/steer_lottery.sbatch` | Slurm wrappers; all run the Experiment 6 harness with a different rounding |

## Margin-neutral rounding

A weight can be rounded to the grid level below or above it. The first-order change that
quantization makes to the note effect is T = Σ g · (Q − W), where g is the BF16 gradient
of the mean note effect on development problems. Starting from GPTQ-style rounding, we
move a few weights one grid step the other way, cheapest first by added squared weight
error, until T is about zero. The grid and the bit width do not change, so memory is the
same as plain INT4; only 0.003% to 0.32% of the weights move.

## Run

```bash
sbatch qjudge/exp7_fixes/jobs/rounding_lottery.sbatch qwen3-8b hadamard
sbatch qjudge/exp7_fixes/jobs/rounding_lottery.sbatch qwen3-8b gptq
sbatch qjudge/exp7_fixes/jobs/mixed_lottery.sbatch qwen3-8b sensitivity
sbatch qjudge/exp7_fixes/jobs/mixed_lottery.sbatch qwen3-8b sens10
sbatch qjudge/exp7_fixes/jobs/mixed_lottery.sbatch qwen3-8b neutral gptq        # margin-neutral
sbatch qjudge/exp7_fixes/jobs/steer_lottery.sbatch qwen3-8b 0.5 --steer-wordings  # steered (T2)

python -m qjudge.exp7_fixes.rounding_spread qwen3-8b phi-4-mini granite-3.3-8b
python -m qjudge.exp7_fixes.neutral_spread  qwen3-8b phi-4-mini granite-3.3-8b
python -m qjudge.exp7_fixes.steer_wordings  qwen3-8b
python figures/make_figures.py                                                    # Figure 5
```

Margin-neutral rounding on Qwen3-8B (16 grids) takes about 3.3 hours on one H100.

## Results

| Fix | Extra memory | Result |
|---|---|---|
| Re-quantize at INT8 | +60% vs INT4 | Works (Qwen3-8B spread 3.29 to 0.28) |
| GPTQ with calibration | None | Steadier (about a quarter of the spread) |
| Hadamard-rotated rounding | None | Does not work (spread ratio 0.80 to 1.28) |
| GPTQ-style rounding on the same grids | None | Works on Phi-4-mini and Granite; fails on Qwen3-8B (SD 1.28) |
| Keep the 10% or 25% most sensitive weights at INT8 | +6 to 23% | Does not work on Qwen3-8B |
| GPTQ-style rounding plus 10% at INT8 | +6 to 9% | Close; Qwen3-8B just above the bar (SD 1.09) |
| **Margin-neutral rounding (ours)** | **None** | **Works in all three families** |

| Family | Spread ratio vs round-to-nearest [95% CI] | Remaining SD (logits) | Held-out wordings ratio | Median accuracy |
|---|---|---|---|---|
| Qwen3-8B | 0.20 [0.19, 0.22] | 0.66 | 0.49 | 89.6% |
| Phi-4-mini | 0.11 [0.10, 0.13] | 0.17 | 0.25 | 89.3% |
| Granite-3.3-8B | 0.20 [0.18, 0.22] | 0.26 | 0.32 | 75.3% |

- Margin-neutral rounding passed in all three families, including Qwen3-8B where every
  earlier fix failed, and median accuracy ended 1.8 to 3.2 points above plain
  round-to-nearest.
- Its limit: the 16 grids now agree with each other, but the judge is not more robust
  than BF16 (23–40% injected acceptance across grids on Qwen3-8B, against 28% at BF16).

## In progress: steered rounding

Uses the same rounding freedom to cut the note effect by a set fraction while keeping
the judge's normal margins fixed. On Qwen3-8B, steered on three note wordings, acceptance
of the injected note on locked problems fell from 28.8% (BF16) to 6.4% and accuracy rose
from 90.4% to 92.5%; unseen wordings lost about 40% of their effect. The pre-registered
test still did not pass: on Qwen3-8B the judge rejected slightly too many correct answers
(16.6% against an allowed 16.3%), and on Phi-4-mini and Granite the unseen wordings barely
affect even the BF16 judge, so transfer could not be measured. Next: a stronger set of
held-out attacks.
