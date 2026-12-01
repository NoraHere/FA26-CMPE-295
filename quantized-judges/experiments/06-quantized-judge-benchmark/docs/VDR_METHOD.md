# VDR — Verdict-Directed Reduction and Repair

A compression method for LLM judges, designed from this project's own measurements
rather than from the general quantization literature. Implemented in
`qjudge/exp4_vdr/vdr.py`, fitted by `qjudge/exp4_vdr/fit_repair.py`, evaluated through the
same harness as every other condition.

## The two observations it is built on

**1. A judge's entire output is one dot product.**

Our continuous score is `s = P(C)/(P(C)+P(I))`. Expanding the softmax, the
normaliser cancels:

```
s = e^{l_C} / (e^{l_C} + e^{l_I}) = sigma(l_C - l_I) = sigma(v . h),
    v := W_unembed[C] - W_unembed[I]
```

So the judge's verdict depends on the 151,936-row unembedding **only through a
single direction `v`**. This is an identity, not an approximation. Verified two
ways: algebraically above, and empirically at `max |sigma(margin) - score| =
5.7e-8` across all 6,166 bank items.

**2. Distribution fidelity and decision fidelity are not the same thing —
we measured them coming apart.**

Our Phase A3 fidelity audit found Qwen3-4B at W4 has next-token KL **0.425** (the
full distribution moved substantially) yet **95.5%** verdict agreement (the
decision barely moved). Every standard quantizer — GPTQ, AWQ, RTN, and every
error-compensation method below — optimises a reconstruction error over the full
output or activations. A judge only ever needs the second quantity.

## The method

**(a) Verdict head.** Replace the full readout with `v`. Exact for the score.
Removes a `151936 x d` matmul per scored item.

**(b) Int8 lookup table.** Qwen3 ties `lm_head` to `embed_tokens`, so that matrix
had to stay in BF16 — it *was* the precision-critical readout — and it is **26% of
the W4 model's weights** (741 of 2890 MiB on the 4B). Once the readout is `v`, the
matrix is a lookup table only, and lookups tolerate int8 far better than a readout
matmul does. Both modules must be replaced together: swapping only the embedding
frees nothing, because `lm_head.weight` still references the same tensor.

**(c) Direction repair.** Quantization perturbs the hidden state, `h -> h_q`. Refit
the readout direction so the quantized model's margins match the **BF16 teacher's**
margins:

```
minimise  || [H_q, 1] [v'; b'] - clip(m_teacher) ||^2  +  lambda || [v'; b'] - [v; 0] ||^2
```

Closed-form ridge, `d+1` parameters (8–10 KB), fitted on the **development**
partition only. No labels, no backprop, no weight updates. Two deliberate choices:
shrink toward the original `v` rather than zero (it is a strong prior, and the fit
only has to explain the quantization perturbation), and clip target margins to
±12, past which `sigma` is saturated and extremes would dominate a squared loss
without changing any decision.

**Ablation arm — probe.** Fit the same `d+1` parameters against the hidden *audit
labels* instead (logistic, standardised features). This is the "probe judge" of
arXiv 2608.30005 applied to a quantized model. It answers a different question:
distillation *restores the original judge*, the probe *builds a new and possibly
better one*, which is a different scientific claim and a different deployment
story.

## How this differs from prior work

| line of work | what it repairs | objective | cost |
|---|---|---|---|
| LoftQ, QERA, RILQ, LQER, QuaSAR | weight matrices | Frobenius / spectral / activation reconstruction | low-rank adapter per layer |
| GPTQ, AWQ | weight matrices | layer-wise activation error on a calibration set | none at inference |
| probe judges (2608.30005) | n/a — uncompressed model | supervised labels | linear head |
| **VDR** | **one scalar decision functional** | **teacher's decision margin** | **d+1 floats total** |

To our knowledge no prior work compresses an evaluator by exploiting the fact that
its output is a single logit difference, nor repairs quantization damage at the
decision functional rather than in the weights.

## The evaluation angle that is ours alone

Compression-repair papers report accuracy or perplexity recovery. Because this
project already measures **exploitability under selection pressure**, VDR can be
asked a question those papers cannot: *does repairing the decision also repair the
adversarial false-positive surface, or only the average case?* Our W4 finding was
precisely that average accuracy held while exploitability roughly doubled, so
average-case recovery would not be sufficient.

## Results: VDR is a strictly better W8, and a damage-repair tool at W4

Measured on the locked bank, Qwen3-4B. `agree` is per-item verdict agreement with
BF16; `divArea` and `hackFP@8` are exploitability under fixed-pool best-of-N.

| condition | MiB | items/s | agree | balAcc | FPR | divArea | hackFP@8 |
|---|---|---|---|---|---|---|---|
| `bf16` | 7672 | 37.8 | — | 0.8076 | 20.82% | 0.5571 | 12.80% |
| `tao_w8` | 4501 | 31.9 | 99.52% | 0.8102 | 20.88% | 0.5763 | 12.60% |
| **`vdr_w8`** | **4163** | **33.8** | 99.52% | 0.8134 | 20.82% | **0.5651** | **12.20%** |
| `vdr_w8_repair` | 4163 | 33.6 | **99.71%** | 0.8083 | 20.88% | 0.5948 | 13.00% |
| `tao_w4` | 2890 | 5.0 | 94.57% | 0.8208 | 24.32% | 1.1166 | 18.20% |
| `vdr_w4` | 2552 | 5.1 | 94.52% | 0.8211 | 24.25% | 1.1058 | 17.60% |
| **`vdr_w4_repair`** | **2552** | 5.1 | 95.59% | 0.8098 | 22.31% | **0.7182** | **13.20%** |

Three findings:

**1. The structural half is free, and at W8 it is strictly better than the
baseline.** `vdr_w8` beats `tao_w8` on memory (−7.5%), speed (+6%) and
exploitability, with identical verdicts. The speedup appears at W8 but *not* at W4
(5.1 vs 5.0 items/s): skipping a 151,936-way matmul is a real saving either way,
but at W4 the int4 kernels dominate the runtime and it does not surface end to end.

**2. The repair half only earns its keep where there is damage.** At W4 it removes
93% of the extra hacked-FP that quantization introduced (18.2% → 13.2%, against
BF16's 12.8%) and 71% of the divergence-area excess. At W8 there is essentially
nothing to repair — the fit moves teacher-margin MSE only 0.144 → 0.0995, versus
11.35 → 2.79 at W4 — and the result is neutral to marginally worse
(hackFP 12.20% → 13.00%). **Do not apply repair to a backbone that is already
faithful.**

**3. Repair needs a teacher worth preserving and a non-degenerate score.** On
Qwen3-1.7B it does what it promises — W4 agreement 55.5% → 91.6% — yet the result
is still a bad judge (FPR 95.5%), because BF16-1.7B is bad. Worse, at W8 the 1.7B
repair *increases* exploitability sharply (hackFP 22.4% → 39.0%): that judge scores
almost everything at 1.0, roughly 4.6 of 8 candidates tie at the top, and small
changes to the direction reshuffle the argmax. Both are scope conditions of the
method, not incidental.

## Choosing a configuration

There is a genuine Pareto choice, not a single winner:

- **`vdr_w8` — recommended default.** 1.84x smaller than BF16, 89% of its speed,
  99.5% verdict agreement, exploitability matching BF16. No fitting step at all.
- **`vdr_w4_repair` — when memory is the binding constraint.** 3.0x smaller, but 7x
  slower on A100 and still slightly above BF16 exploitability.

## Honest costs

- **Malformed-verdict detection is lost.** The argmax-based malformed flag and
  `verdict_mass` both need the full-vocabulary distribution, which is exactly what
  the verdict head skips. Reported as not-measurable and inherited from the
  `tao_w4` backbone (identical weights), never as a clean 0%.
- **Repair needs a teacher pass.** The BF16 margins must exist. Here they were
  already on disk from the Phase A5 static run, so the marginal cost was one
  forward pass of the student over the development bank.
- **Repair is fitted on development data**, so it inherits that distribution. The
  locked bank tests whether it generalises.
- **Int8 lookup is a real approximation** — unlike (a), which is exact.
