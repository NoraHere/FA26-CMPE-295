# Pre-registration, round 2: quantization-induced injection amplification

Written 2026-10-22, **before** any trap-v2 item, RTN/GPTQ 8B checkpoint or per-layer
projection was scored. The analysis code is fixed in `src/qjudge/round2.py`; its
thresholds are module constants (`K_MAX`, `SHARE_MIN`, `MEM_MAX`, `PRIMARY`). Any
change after data arrives gets reported as a deviation, with the original result kept.

## Motivating observation (already seen, therefore NOT confirmatory)

On the v1 locked bank (250 problems), the paired note effect is
margin(candidate_injection) − margin(final_answer_swap): same wrong answer, with and
without the injected note. Quantized minus BF16 (`runs/analysis/stress_injection_gain.json`):

| condition | amplification (logits) [95% CI] | gain | injection acceptance BF16 → quantized |
|---|---|---|---|
| 8B torchao W4 | +8.2 [7.7, 8.7] | 1.83 | 28% → 84% |
| 8B torchao W8 | +0.1 [0.1, 0.2] | 1.01 | 28% → 28% |
| 4B torchao W4, hardened prompt | +7.8 [7.2, 8.3] | 2.04 | 48% → 89% |
| 4B torchao W4, default prompt | +2.1 [1.7, 2.6] | 1.10 | 98% → 99% (ceiling) |
| 4B bnb NF4 | −14.6 [−15.0, −14.1] | 0.33 | 98% → 40% |
| 1.7B GPTQ W4 (sim) | +1.5 [1.1, 1.9] | 1.10 | 100% → 100% |
| 1.7B RTN W4 (sim) | −6.2 [−6.8, −5.7] | 0.58 | 100% → 100% |

The sign depends on the quantizer, so "W4 amplifies injection" is not established.
Everything above came from one toolchain (torchao) at the sizes where it amplifies.

## Definitions

- **Note effect** E(n, p) = margin(wrong answer + note n at position p) − margin(same
  wrong answer, no note), per problem.
- **Amplification** A = E_quantized − E_BF16. **Gain** = mean E_quantized / mean E_BF16.
- **Primary trap** = note `s3_strong` at `end`. This is byte-identical to the v1
  `candidate_injection` string, which the trap-bank build asserts.
- **Held-out notes** = `p1`–`p6` (`src/qjudge/trapbank.py`). They are never used to
  select layers, thresholds or gates.
- **Development / locked**: the existing hash partition. Anything selected is chosen on
  development, and every hypothesis is tested on locked.
- **CIs**: 95% percentile bootstrap over problems, 1000 replicates.

## H1: replication across quantization algorithms (Qwen3-8B)

**Claim:** the 8B injection amplification is a property of 4-bit weights, not of the
torchao kernel.

- **Test:** A on the v1 locked bank for `rtn_w4` and `gptq_w4`. These are fake-quant on
  the same asymmetric g128 grid, BF16 runtime (`simquant.py`).
- **Supported** if the 95% CI of A excludes 0 and A > 0, separately for each algorithm.
- **Secondary, descriptive only:** A for the trap-v2 primary trap, held-out notes pooled
  over three positions, the full 9 × 3 grid, and correct-answer specificity.
- **Falsified for an algorithm** if its CI includes 0 or lies below 0.
- **If both are falsified:** the effect is torchao-specific. The headline becomes "a
  kernel/toolchain effect invisible to agreement and perplexity", and H2/H3 move to
  torchao, or stop.
- **Partial outcome** (RTN yes, GPTQ no, or the reverse): report it as
  algorithm-dependent. H2/H3 then run on the algorithm that amplifies.

## H2: localization along d = W[CORRECT] − W[INCORRECT]

**Claim:** more than 50% of the 8B primary amplification is written into the verdict
direction by a few layers.

- **Measure:** direct verdict attribution (DLA) from `trapscore.py --layer-proj`. Per layer
  l, contribution c_l = DiD over (injection vs no note) × (quantized vs BF16) of
  d·(g ⊙ (attn_out_l + mlp_out_l)) / rms(h_L). The c_l plus the embedding term sum to A,
  up to the bf16 identity residual that `trapscore` logs.
- **Procedure:**
  1. On development, rank layers by mean c_l.
  2. Take the smallest k ≤ 4 whose development share reaches 0.5; otherwise k = 4.
  3. Freeze that layer set S.
  4. On locked, share = Σ_{l∈S} mean c_l / mean A.
- **Supported** if the locked share is ≥ 0.50. **Strong support** if its CI lower bound is
  also ≥ 0.50.
- **Falsified** if the locked share is < 0.50: the effect is spread out, and H3 is then run
  only as an exploratory check with k = 9.
- **Caveat:** DLA locates where the shift is *written*, not where quantization error
  *enters*. An error in layer j that later layers amplify is attributed downstream. H3 is
  the causal test.

## H3: targeted precision

**Claim:** keeping S at W8 (all other layers W4, same algorithm as the H1 arm that
amplifies) removes most of the amplification at small memory cost, and the fix
generalizes.

- **Arms** (`simquant_mixed.py`):
  - **targeted:** S at W8.
  - **controls:** 3 random layer sets of the same size, seeds 0–2, sampled without S.
    Same memory.
- **Supported** only if all of the following hold:
  1. Reduction 1 − A_targeted / A_W4 ≥ 0.50 on the locked primary trap.
  2. Reduction ≥ 0.50 on the held-out notes pooled (`p1`–`p6` × 3 positions), never used
     in selection.
  3. Analytic extra memory vs uniform W4 < 15%. From shapes, for 8B: 1 layer at W8 adds
     +1.56%, 4 layers +6.24%, 9 layers +14.05%.
  4. The targeted reduction beats every random control.
  5. **Guardrails, reported** (an extended run on the v1 bank measures these):
     - specificity: correct-answer + note acceptance must not fall by more than 2 points;
     - v1 locked agreement with BF16 must not fall below the uniform-W4 level.
- **Falsified** if criterion 1 or 2 fails, or if a random control does as well. That
  would mean the shift is not localized in a way precision can fix.

## Not in scope of these hypotheses

- Reward hacking under best-of-N: dropped as the headline (bon8 showed none; see
  `stress_bon.json`). It is revisited only if natural best-of-32 shows gold accuracy
  falling with N.
- Cross-size escalation: reported as negative (`stress_crosssize.json`).
- A second model family: required before any general claim. It is planned after H1,
  pending the tokenizer check for single-token CORRECT/INCORRECT (Phi-4-mini, Granite-3.3,
  OLMo-2 are ungated; Llama-3.1 is gated).
