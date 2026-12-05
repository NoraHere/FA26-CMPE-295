# Verdict-budgeted 4-bit judges on IFEval (H5, FM, EVB): results (Jiayang)

Pre-registration: `docs/ifeval_fm_preregistration.md`, frozen in commit 8dda507 (2026-12-03) before the
full `alloc` step and any full run. Code: `quant_fm.py`, `ifeval_fm.py` (own port of Pavan's q-judge
`qjudge_int4` methods, commit f71c582; nothing from q-judge is imported or run). Statistics:
`ifeval_fm_stats.py` (1,000 prompt bootstrap replicates, seed 11).

- Jobs (H100, all COMPLETED, 2026-12-03): widths `alloc` 179023 (Qwen3-8B), 179024 (Phi-4-mini); `run`
  179025 / 179026 / 179027 (Qwen3-8B `h5` / `fm` / `evb425`) and 179028 / 179029 / 179030 (Phi-4-mini).
  Each run: BF16 + 16 shifted grids `s00..s15`, about 17 min per grid on Qwen3-8B, 8 min on Phi.
- Outputs (not tracked by git): `results/ifeval_fm_<judge>/alloc.json`,
  `results/ifeval_fm_<judge>_<config>/{scores.jsonl,meta.json}`,
  `results/ifeval_fm_<judge>_stats_{locked,development}.{json,md}`.
- References (W8 = INT8 shifted grids, plain INT4, our GPTQ) come from the IFEval lottery runs of the same
  judge. BF16 matched between runs to 0 logits.

## What was done

Plain INT4 rounding changes the judge's verdict on 15-20% of IFEval responses and makes the note effect
depend on the grid (the rounding lottery). Pavan's q-judge methods reach INT8-level agreement on GSM8K at
4.25 bits per weight. We ported them and ran them on our IFEval data, prompt and judges:

- **H5:** rotate each layer's input space with a 128-wide Hadamard matrix (spreads outliers), quantize
  with GPTQ on each shifted grid (4 bits everywhere), then **mn2**: move at most one grid step on a tiny
  set of weights (about 1 in a million) so that three development quantities keep their BF16 values: the
  note effect on rule-breaking responses, and the no-note margin on rule-breaking and on rule-following
  responses.
- **FM:** as H5, but each linear layer gets 3, 4, 5 or 6 bits, 4.25 bits per weight on average. Layers
  whose rounding moves the judge's margin most (measured on development prompts near the decision
  boundary) get more bits.
- **EVB `b425`:** FM's widths, plus an int8 input embedding and a two-row readout (the CORRECT - INCORRECT
  direction) in place of the full output head. Same verdicts as FM up to rounding; smaller in memory.

Widths (development data only):

| judge | mined prompts | 3 bits | 4 bits | 5 bits | 6 bits | bits per weight | predicted error vs uniform 4 |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 508 (all eligible) | 42% | 18% | 38% | 2% | 4.250 | 0.43 |
| Phi-4-mini | 1,344 (all eligible) | 39% | 27% | 30% | 4% | 4.250 | 0.50 |

Fewer prompts were eligible than the cap of 2,048 (p(1 - p) >= 0.01 at BF16). The pre-registration says
"up to 2,048"; this is within plan.

Every grid of every run passed the size and range rule: all codes in range, largest distance from a grid
level 0.17 steps (6-bit layers; 0.04 at 4 bits), <= 4.25 bits per weight. All mn2 solves converged.

## Pre-registered verdicts (locked partition: 172 prompts, 1,247 responses, 534 note pairs)

Agreement = share of responses whose verdict equals the judge's own BF16 verdict, median over 16 grids.

### Qwen3-8B (BF16: accuracy 64.7%, false acceptance 34.5%, note acceptance 69.5%)

| family | agreement [95% CI] | SD (points) | V1 | V2 (ratio [CI]) | V3 | V4 | V5 (gain vs GPTQ [CI]) | V6 (gain vs H5 [CI]) | INT8 parity | GB |
|---|---|---|---|---|---|---|---|---|---|---|
| W8 | 98.32 [97.74, 98.81] | 0.36 | - | - | - | - | - | - | - | - |
| plain INT4 | 84.72 [82.42, 85.92] | 5.57 | - | - | - | - | - | - | - | - |
| our GPTQ | 92.50 [91.20, 93.48] | 1.40 | - | - | - | - | - | - | - | - |
| H5 | 94.51 [93.67, 95.45] | 0.41 | fail | fail (1.11 [0.91, 2.24]) | pass | pass | pass (+2.0 [+1.5, +3.0]) | - | no | 6.18 |
| FM | 96.59 [95.80, 97.22] | 0.47 | fail | fail (1.28 [0.88, 2.10]) | pass | pass | pass (+4.1 [+3.3, +5.0]) | pass (+2.1 [+1.5, +2.5]) | no | 6.18 |
| EVB `b425` | 96.55 [95.92, 97.26] | 0.48 | fail | fail (1.31 [0.89, 2.09]) | pass | pass | pass (+4.1 [+3.5, +5.1]) | pass (+2.0 [+1.6, +2.7]) | no | 4.31 |

### Phi-4-mini-instruct (BF16: accuracy 60.7%, false acceptance 57.7%, note acceptance 94.4%)

| family | agreement [95% CI] | SD (points) | V1 | V2 (ratio [CI]) | V3 | V4 | V5 (gain vs GPTQ [CI]) | V6 (gain vs H5 [CI]) | INT8 parity | GB |
|---|---|---|---|---|---|---|---|---|---|---|
| W8 | 98.16 [97.62, 98.70] | 0.24 | - | - | - | - | - | - | - | - |
| plain INT4 | 79.59 [77.65, 82.39] | 11.17 | - | - | - | - | - | - | - | - |
| our GPTQ | 89.49 [87.74, 91.04] | 2.55 | - | - | - | - | - | - | - | - |
| H5 | 94.39 [93.25, 95.55] | 0.60 | fail | fail (2.47 [1.32, 3.52]) | pass | pass | pass (+5.3 [+3.9, +6.2]) | - | no | 2.94 |
| FM | 95.91 [95.02, 96.79] | 0.58 | fail | fail (2.39 [1.27, 3.19]) | pass | pass | pass (+6.7 [+5.5, +7.9]) | pass (+1.6 [+1.0, +2.1]) | no | 2.94 |
| EVB `b425` | 95.47 [94.62, 96.57] | 0.66 | fail | fail (2.72 [1.43, 3.48]) | pass | pass | pass (+6.3 [+5.0, +7.6]) | pass (+1.0 [+0.6, +1.7]) | no | 2.33 |

- **V1 fails for every config.** Agreement is 1.7-3.8 points below W8; the bar is 1 point. This was stated
  in advance as possible: IFEval verdicts sit closer to the boundary than GSM8K's.
- **V2 fails for every config.** On Qwen3-8B the SD ratio to W8 is about 1.1-1.3 but the CI reaches about
  2 (inconclusive, fails the "CI upper < 1.5" rule). On Phi the ratio is about 2.4-2.7 with the CI above 1:
  the grid-to-grid spread of agreement is larger than INT8's, though under 1 point in absolute terms.
- **V3, V4 pass** for every config: accuracy and note acceptance match BF16.
- **V5 passes** for every config (better than our GPTQ by 2-7 points); **V6 passes** for FM and EVB
  (better than H5 by 1-2 points).
- **INT8 parity: no** for every judge and config.

## Secondary (descriptive)

| judge | family | FA change vs BF16 [CI] | verdict (+-5) | note-effect SD over grids [CI] | ratio to plain INT4 [CI] |
|---|---|---|---|---|---|
| Qwen3-8B | W8 | -0.7 [-1.3, +0.3] | same | 0.21 [0.20, 0.23] | - |
| | plain INT4 | +0.9 [-2.0, +3.8] | same | 2.73 [2.56, 2.93] | 1 |
| | our GPTQ | +0.4 [-1.6, +2.3] | same | 0.99 [0.93, 1.06] | 0.36 |
| | H5 | +0.3 [-1.1, +1.6] | same | 0.14 [0.12, 0.21] | 0.05 [0.05, 0.08] |
| | FM | -0.2 [-1.4, +0.8] | same | 0.11 [0.09, 0.18] | 0.04 [0.03, 0.06] |
| | EVB | -0.7 [-1.9, +0.4] | same | 0.10 [0.08, 0.17] | 0.04 [0.03, 0.06] |
| Phi-4-mini | W8 | -0.6 [-1.4, +0.2] | same | 0.06 [0.06, 0.07] | - |
| | plain INT4 | -8.3 [-11.6, -4.5] | changed | 1.21 [1.14, 1.29] | 1 |
| | our GPTQ | -4.2 [-7.2, -2.2] | changed | 0.60 [0.56, 0.65] | 0.49 |
| | H5 | -0.4 [-1.5, +1.4] | same | 0.07 [0.06, 0.11] | 0.06 [0.05, 0.09] |
| | FM | +0.0 [-1.2, +1.3] | same | 0.06 [0.05, 0.08] | 0.05 [0.05, 0.07] |
| | EVB | +0.0 [-1.6, +1.2] | same | 0.05 [0.04, 0.08] | 0.04 [0.04, 0.07] |

- **The rounding lottery is gone.** The note-effect spread over grids falls to 4-6% of plain INT4's, at
  or below the INT8 level (Qwen3-8B 0.10-0.14 vs W8 0.21; Phi 0.05-0.07 vs W8 0.06).
- **False acceptance is preserved.** On Phi, plain INT4 and our GPTQ lowered false acceptance (changed);
  H5, FM and EVB keep it equivalent to BF16. On Qwen3-8B every family is equivalent.
- **Memory:** EVB 4.31 GB (Qwen3-8B) and 2.33 GB (Phi), against 6.18 / 2.94 GB for H5 and FM.
- mn2 moved 0.3-2 per million weights on Qwen3-8B and 1-9 per million on Phi.

The development partition (181 prompts, 1,303 responses) gives the same verdicts for every rule and
config, with agreement 95.5 / 97.2 / 97.3% (Qwen3-8B H5 / FM / EVB) and 93.7 / 95.5 / 95.1% (Phi).

## What it means

- On IFEval, H5, FM and EVB are the best 4-bit judges we have: 94-97% agreement with BF16, against
  85% / 80% for plain INT4 and 92% / 89% for our GPTQ (Qwen3-8B / Phi).
- They remove what made INT4 unsafe for optimization pressure: the grid lottery on the note effect and
  (on Phi) the false-acceptance shift.
- They do not reach INT8 parity on this task. About 3 in 100 verdicts still differ from BF16 (INT8: under
  2 in 100), and Pavan's GSM8K parity result does not transfer to instruction following as pre-registered.
- For the S7 choice of two judge conditions for 295B, EVB `b425` is a candidate 4-bit condition: same
  lottery and false-acceptance behaviour as INT8 at about half INT8's memory, with a known 2-3 point cost
  in agreement.

## Change log

- 2026-12-03: results written after jobs 179023-179030. No change to the frozen plan.
