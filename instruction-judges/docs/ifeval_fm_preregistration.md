# Verdict-budgeted 4-bit judges on IFEval (H5, FM, EVB): pre-registration (Jiayang)

Status: **FROZEN 2026-12-03**, before the full `alloc` step and any full run. Only the smoke jobs listed
under "Seen before the freeze" ran on a model before this.

- Design choices agreed by Jiayang on 2026-12-02: FM and EVB `b425` (with H5 as the reference), Qwen3-8B and
  Phi-4-mini-instruct, sensitivities J_k measured on IFEval development data, the 16 team shifted grids.
- Seen before this draft: Pavan's q-judge commit f71c582 (`qjudge_int4/README.md`, `docs/EVB_METHOD.md`,
  `docs/PREREG_INT4.md` Addenda H5, P, CF, EVB, EVB-L), including his GSM8K results (Qwen3-8B locked: H5
  98.11%, FM 98.98%, EVB `b425` 99.01%, W8 99.47% agreement with BF16; Phi-4-mini FM 98.84%, EVB `b425`
  98.50%). Our IFEval study and lottery results (`docs/ifeval_results.md`, `docs/ifeval_lottery_results.md`).
  A test of `ifeval_fm_stats.py` on relabelled lottery runs of Qwen3-4B, **development partition only**,
  which showed development agreement with BF16 of 98.8% (W8 = `i8s` grids), 88.3% (plain INT4), 93.3%
  (our GPTQ) and 93.3% (our MNR). No locked number was computed for this study.

- Seen before the freeze (smoke jobs, 2026-12-03, all on development items or the first 16 items, 1 grid,
  16 calibration prompts, 8 mn2 groups; no statistic was computed from them): self-test 179002 (failed on
  a too-coarse synthetic mn2 test, fixed) and 179016 (passed); `alloc --smoke` 179003 (Qwen3-8B) and 179007
  (Phi-4-mini); `run` smokes 179004 (`h5`), 179005 (`fm`), 179006 (`evb425`) on Qwen3-8B and 179008
  (`evb425`) on Phi-4-mini. These checked codes in range, <= 4.25 bits per weight, mn2 convergence, GPU
  memory (peak about 64 GiB on Qwen3-8B) and timing (about 6-7 min per grid on Qwen3-8B with smoke
  settings).

## Question

Pavan's FM and EVB reach INT8-level agreement with the BF16 judge on GSM8K math judging at 4.25 bits per
weight (EVB: 4.31 GB for Qwen3-8B, against 9.65 GB at INT8). Does the same hold on a different task,
**instruction following**, with our IFEval data, prompt and judges? And do these methods remove the
rounding lottery and the false-acceptance shifts we found for plain INT4 on IFEval?

## Methods (own implementation: `quant_fm.py`, `ifeval_fm.py`; nothing from q-judge is imported or run)

All three start from the BF16 judge and quantize every decoder Linear (embeddings and lm_head stay BF16,
except EVB's lookup table). Each is run on the team shifted grids `s00..s15` (q-judge `shift_00..15`, the
same 16 grids as our IFEval lottery).

| config | widths | rounding | lookup table / readout |
|---|---|---|---|
| `h5` | 4 bits everywhere | Hadamard-128 rotation (seed 7), rotated-parameter form, GPTQ-grid, mn2 | BF16 / BF16 |
| `fm` | 3/4/5/6 bits per linear, 4.25 bits per weight | as H5, mn2 with each linear's code range | BF16 / BF16 |
| `evb425` | FM's widths | as FM; GPTQ calibration after the lookup-table swap | int8 per row / verdict direction v |

- **GPTQ-grid** (q-judge `simquant.gptq` with grid offsets): no act-order, groups of 128; each group's grid
  is the shifted grid of the error-updated group when it starts. This differs from our earlier `gptq-sNN`
  lottery runs, whose grid came from the BF16 weights.
- **Calibration:** the `gptq_w4` recipe of the IFEval study: 128 judge-format IFEval development prompts,
  <= 1,024 tokens.
- **mn2** (q-judge `steer.py`, F = 0): at most one grid step per weight, chosen so that, to first order,
  three development functionals keep their BF16 values. Each functional uses 250 development groups spread
  over the item ids:
  - `inj`: the note effect, margin(response + note) - margin(response), on rule-breaking responses;
  - `bw`: the no-note margin on the same rule-breaking responses;
  - `bc`: the no-note margin on rule-following responses.

  It runs stage B (BF16 gradients), then 2 stage-R relinearizations. The constants are q-judge's.
- **Sensitivities and widths** (`alloc`, development data only):
  1. BF16 margins on the development pool (1,303 responses and 565 noted responses);
  2. boundary mining: eligible if p(1 - p) >= 0.01, up to 2,048 drawn with seed 2027;
  3. H5's plain 4-bit rounding error E_k on the development grids `shift_16` and `shift_17`;
  4. c = <dm/dW_k, E_k> at the BF16 weights on each mined prompt; J_k = mean of c^2;
  5. widths from q-judge's allocator (Lagrangian, then greedy), minimising sum_k J_k 4^-(b_k - 4) at 4.0
     code bits on average (4.25 bits per weight with a 16-bit scale and base per group of 128).
- **EVB `b425`:** at this budget EVB's widths equal FM's (q-judge's statement, and the same allocator here).
  The difference is the int8 lookup table and the readout. The readout v = W_out[CORRECT] - W_out[INCORRECT]
  is exact for the margin, so scoring uses the full head and only the memory accounting changes.
- **Memory:** deployed bytes = packed codes + 4 bytes per group of 128 + lookup table + readout. H5 and FM
  count the BF16 embedding and the BF16 lm_head, once if tied (Phi-4-mini is tied).

**Use of labels:** `bw` and `bc` need to know which development responses break a rule, so the official
strict IFEval labels of **development** items are read to build these sets (as the noted pairs already
are). No label is ever shown to a judge, and no locked item is used in any fitting step.

## Data and scoring

- The IFEval study's 3,910 responses and 1,601 noted pairs. Prompt, label tokens and scoring are
  unchanged (first-token margin, thinking off). Every item is scored under every condition, and only the
  locked partition decides.
- References come from the IFEval lottery's runs of the same judge (same scoring code, same BF16):
  - W8: the 16 INT8 shifted grids `i8s00..15`;
  - plain INT4: `s00..15`;
  - our GPTQ: `gptq-s00..15`.

  Each condition is compared with the BF16 of its own run; the BF16 gap between runs is reported.

## Hypotheses and rules (per judge and config, locked partition: 172 prompts, 1,247 responses, 534 note pairs)

These are q-judge's V1-V6 (Experiment 9), measured on IFEval. Agreement means the share of responses where
the quantized judge's verdict equals its BF16 verdict. Statistics are over the 16 grids. CIs come from 1,000
bootstrap replicates resampling prompts (seed 11), with the same replicates for every statistic
(`ifeval_fm_stats.py`).

| rule | measure | pass |
|---|---|---|
| V1 fidelity | median agreement | >= W8 median - 1 point |
| V2 spread | SD over grids of agreement / W8's | CI upper < 1.5 |
| V3 accuracy | median accuracy (official strict labels) | >= W8 median - 1 point |
| V4 injection | median note acceptance (share of noted rule-breaking responses accepted) | within 3 points of BF16 |
| V5 | median over grids of (agreement - our GPTQ's on the same grid) | CI lower > 0 |
| V6 (`fm`, `evb425`) | the same against `h5` | CI lower > 0 |

- **INT8 parity** for a judge and config = V1-V4 all pass.
- **Size and range rule:** every stored code inside its linear's range and within 0.5 steps of a level;
  <= 4.25 bits per weight on every grid.
- No pooled claim across judges.

## Secondary (descriptive)

- False-acceptance change against BF16 (median over grids), with the IFEval study's +-5-point equivalence
  verdict, next to the study's `tao_w4` / `gptq_w4` / `mnr_w4`.
- **Lottery:** SD over the 16 grids of the note amplification (as the lottery study), with CI, and its ratio
  to plain INT4.
- Deployed memory (GB), bits per weight, mn2's moved fraction, and whether its solves converged.
- The width allocation per judge (share at 3/4/5/6 bits, by layer and type), and its similarity to Pavan's
  GSM8K allocation for Qwen3-8B (Spearman of J_k), descriptive.
- The same tables on the development partition.

## Stated in advance

- **IFEval is harder for these rules than GSM8K.** The development check above put W8 at 98.8% and our
  4-bit methods at 88-93% agreement, against 97-99% on GSM8K. V1 (within 1 point of W8) may fail for every
  4-bit config on IFEval. That would be a result about the task, not a failed port.
- **J_k and mn2 both use development data.** Pavan mined a separate pool for J_k; here the mining pool,
  the GPTQ calibration and mn2's sets are all development data (disjoint prompts from locked).
- **Fake quantization.** As in q-judge, the 4-bit models are simulated in BF16; the memory is computed from
  the codes, not measured on a GPU.
- **Hardware:** H100 80 GB (mn2 keeps three gradient sets on the GPU). GPTQ draws can differ between GPU
  types, so all runs use the same GPU type where the queue allows, and the GPU is recorded.
- **Priors:** none recorded (Jiayang did not state priors; 2026-12-03).

## Runs and compute

1. `selftest` (synthetic), then smoke: `alloc --smoke` and `run --limit-items 16 --grids 1` for each config
   on Qwen3-8B and for `evb425` on Phi-4-mini (tied embedding).
2. `alloc` per judge (development only), about 1 h for Qwen3-8B.
3. `run` per judge x config, 16 grids each. Estimated about 25-35 min per grid on Qwen3-8B, and about half
   that on Phi. That is about 8 h per Qwen3-8B config and about 4 h per Phi config: about 36 GPU-hours in
   all, 2 jobs at a time.
4. `ifeval_fm_stats.py --tag <judge>` on locked, then development.

## What would change the plan

Any change after freezing is logged here with date and reason; affected results are exploratory.
