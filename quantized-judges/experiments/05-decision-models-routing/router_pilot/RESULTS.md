# Local open-source judge-router pilot

Completed November 15, 2026 (local time). Run locally; no HPC jobs were used for this pilot.

## Answer

**An open-source decision model can run the routing mechanism on this PC. This test does not establish that it improves on our strong GPTAQ judge.** Vela's prespecified policy produced five more correct judgments, but the paired confidence interval includes no gain. Use GPTAQ alone as the simpler current baseline; treat Vela routing as an experimental option requiring pair-specific validation and an end-to-end cost measurement.

## What ran

Model: `vllm-sr/Vela-2.0-0.8B`, revision `326b01d81f61fff7fd4ae570e54b87a49119e490`, Apache-2.0, 756M parameters reported by its publisher. Local RTX 5070, WSL, official Torch reference fallback. FP32 parameters, BF16 backbone autocast, FP32 heads. Published choice/score temperatures retained; optional additional Noul calibration off, as in the publisher default. This fallback is not evidence of parity with the publisher's fused-kernel benchmarks.

Vela received each complete saved judge request and the same two fixed questions: need for BF16 escalation and predicted difficulty. It received no gold labels or saved model outcomes. It generated structured decisions, not judge answers. All 1,800 requests completed without invalid outputs or truncation. The maximum rendered input was 884 tokens. All sixteen repetitions of the first request matched its initial raw logits and answers exactly; this checks that one request, not repeatability of the whole panel.

The judge pair is **the same Qwen2.5-3B-Instruct model in BF16 versus native 4-bit GPTAQ**, not a larger versus smaller model. Judge outcomes came from the archived A100 experiment. Only the router ran newly on this PC. The analysis is retrospective on a historically exposed panel, not a new held-out judge benchmark or measured end-to-end serving system.

The 300 original question groups each have six variants. A frozen hash split assigned 75 groups / 450 requests to threshold calibration and 225 groups / 1,350 requests to TEST. Variants stayed together. The primary threshold was the DEV 75th percentile of escalation score, with strict-greater-than selection. It was not chosen from TEST accuracy. The protocol, source, questions and implementation were frozen before inference. Confidence intervals use 10,000 paired question-group bootstrap samples, seed 295001, with thresholds held fixed.

## Primary result: BF16 versus GPTAQ-JUDGE

- Always GPTAQ: **1,300 / 1,350 correct, 96.30%**; zero BF16 calls.
- Always BF16: **1,297 / 1,350, 96.07%**; all requests use BF16.
- Vela primary routing: **1,305 / 1,350, 96.67%**; **337 BF16 calls (24.96%)**, with 1,013 requests staying on GPTAQ.
- Relative to GPTAQ: seven rescued errors and two new errors; net **+5**, or **+0.37 percentage points**, 95% CI **[-0.15, +0.89]**.
- Relative to same-rate random routing: +0.43 percentage points, 95% CI **[-0.02, +0.87]**. Random is an analytic expected accuracy, not a separately run learned model.
- Vela captured **7 of 17** errors that BF16 could fix. Both models were wrong on 33 requests, so escalation cannot solve those cases.

The prespecified accuracy-advantage criterion fails because both comparison intervals include zero. The preliminary one-percentage-point BF16-preservation margin passes with over 50% offload, **but always-GPTAQ also meets that preliminary margin**. Thus this result does not establish a need for a router. The BF16 comparison alone would give a misleadingly favorable impression.

All frozen secondary policies are retained: risk10 gives 1,299 correct / 148 BF16 calls; risk50 gives 1,303 / 619; difficulty25 gives 1,303 / 303; prompt-length25 gives 1,301 / 384. None establishes accuracy superiority over both GPTAQ and same-rate random routing. These are sensitivity analyses, not a search for a replacement primary winner.

## Weaker GPTQ sensitivity

With the same router decisions but the older plain GPTQ-WIKI judge, accuracy changes from **1,197 / 1,350 (88.67%)** to **1,216 / 1,350 (90.07%)**. This is 23 rescues and four breaks, net +19; delta +1.41 percentage points, 95% CI [+0.67, +2.22]. However, same-rate random routing expects **90.52%**, and always-BF16 achieves 96.07%. The router's difference from random is -0.44 percentage points, 95% CI [-1.05, +0.18]. Improvement over a weaker quantizer alone does not demonstrate intelligent routing.

## Difficulty and overhead

Under the frozen score bands, TEST contains **558 predicted-easy and 792 predicted-medium requests, with zero hard or very-hard assignments**. These are model predictions, not independently validated difficulty labels. The model therefore did not demonstrate reliable coverage of four difficulty tiers. All five net primary gains came from the medium band; easy-band routing had no net gain. The observed scores should not be relabeled after seeing outcomes to manufacture balanced tiers.

Measured GPU-synchronized per-request router latency: **mean 86.31 ms, median 85.36 ms, p95 96.75 ms**. Model load took 6.36 s and the separate warmup 0.84 s. The 1,800 measured requests took 155.36 s in aggregate. Peak Torch-allocated GPU memory was **3.83 GiB**, peak reserved **3.91 GiB**; these are allocator measurements, not total GPU process/system consumption. Local model execution used no paid inference API.

Judge latency and power were not measured on the same machine, so no net speed, energy or dollar savings are claimed. For sequential routing to one judge, measured mean router overhead `r` must satisfy `r < (1-p) * (tBF16-tQ)` to beat always-BF16 latency. At this observed BF16 fraction, the mean BF16-minus-quantized latency gap would need to exceed about **115 ms** merely to cover the router's mean overhead. This is a derived break-even condition, not a measured saving.

## Best use and smallest next experiment

1. Keep GPTAQ as the default comparator and do not assume BF16 is always correct. A router must predict the **benefit of switching for this exact pair**, not generic task difficulty.
2. On a new development set, learn/calibrate a lightweight pair-specific predictor using separate labels for BF16-rescues, BF16-breaks and both-wrong cases. A simple trained classifier or GLiNER embedding/classification baseline is worth comparing before paying for another large router. This training has not been run.
3. Freeze the rule and evaluate once on fresh question groups. Include always-GPTAQ, always-BF16, prompt length, same-rate random and the label-informed oracle ceiling. Include independently defined difficulty coverage if that is the research claim.
4. Measure the router plus both judges on the same hardware, including loading/memory constraints and short-verdict latency. Fail closed on invalid router outputs and validate distribution-shift behavior before any deployment.

## Targeted model research

- [Vela 2.0 0.8B](https://huggingface.co/vllm-sr/Vela-2.0-0.8B): chosen for this pilot, dedicated typed decisions and permissive Apache-2.0 release. Tested locally here. Publisher benchmarks do not prove pair-specific routing quality.
- [GLiNER2.5-Decide 340M](https://huggingface.co/fastino/GLiNER2.5-Decide): lightweight Apache-2.0 alternative for operational classification, not tested here.
- [Liquid d1-3B](https://huggingface.co/LiquidAI/d1-3B): larger open-weight decision model, custom LFM license; not described as Apache/MIT and not tested here.
- [RouteLLM](https://github.com/lm-sys/RouteLLM): established Apache-2.0 routing framework. Its default hosted-embedding examples are not automatically a fully local free setup or calibrated for this judge pair.

The broader shortlist and caveats, including ArchRouter and Perplexity Flash, are in `research-shortlist001.json`. This is a targeted practical shortlist, not an exhaustive leaderboard or a universal best-model claim. Free local execution still has hardware and electricity costs.

Files here: `PROTOCOL.md` (rules fixed before the run), `prepare_inputs.py`, `run_router.py`, `analyze_router.py`, `test_router.py`, and `results/analysis.json` (all policies, both pairs, strata and confidence intervals).
