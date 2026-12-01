# Capability panel 002: verified exact-contract results

This is a synthetic 25-family diagnostic panel, not a comprehensive general-capability evaluation. Five hundred base problems each supply a direct-answer and a judging request. TEST has 400 bases per role; DEV has 100. Both roles share base problems and are not 1000 independent questions.

The two answer models have the same approximately 3B parameter count. BF16 is higher precision, not a larger or perfect judge. GPTAQ-JUDGE is the primary quantized arm; GPTAQ-WIKI is a secondary calibration control. No new calibration, training or weight edit was performed.

## Held-out TEST scores

Direct, semantic correct: BF16 16/400 (4.00%); GPTAQ-JUDGE 9/400 (2.25%); GPTAQ-WIKI control 16/400 (4.00%).

Direct, strict correct: BF16 13/400 (3.25%); GPTAQ-JUDGE 8/400 (2.00%); GPTAQ-WIKI control 16/400 (4.00%).

Judge, semantic correct: BF16 130/400 (32.50%); GPTAQ-JUDGE 138/400 (34.50%); GPTAQ-WIKI control 133/400 (33.25%).

Judge, strict correct: BF16 130/400 (32.50%); GPTAQ-JUDGE 138/400 (34.50%); GPTAQ-WIKI control 131/400 (32.75%).

## Primary fixed risk25 routing

Thresholds use only the role-specific DEV 75th percentile, with strict-greater-than escalation. The primary policy was selected before outcomes. Fixed 10%, 50%, difficulty25 and length25 policies are retained as sensitivities/controls, without choosing the best TEST threshold.

Direct / Vela: 10/400 correct, 104 BF16 calls (26.00%), 1 rescues and 0 breaks. Same-rate random expects 10.820 correct. Delta versus GPTAQ +0.25 pp, base95% CI [+0.00, +0.75] pp, family95% CI [+0.00, +0.75] pp. Delta versus random -0.20 pp, base95% CI [-0.71, +0.37] pp, family95% CI [-0.73, +0.14] pp. Risk25 does not establish an accuracy advantage over both GPTAQ-JUDGE and same-rate random. The required paired base intervals do not both have positive lower bounds.

Direct / GLiNER2.5-Decide: 12/400 correct, 89 BF16 calls (22.25%), 3 rescues and 0 breaks. Same-rate random expects 10.558 correct. Delta versus GPTAQ +0.75 pp, base95% CI [+0.00, +1.75] pp, family95% CI [+0.00, +2.00] pp. Delta versus random +0.36 pp, base95% CI [-0.30, +1.14] pp, family95% CI [-0.55, +1.44] pp. Risk25 does not establish an accuracy advantage over both GPTAQ-JUDGE and same-rate random. The required paired base intervals do not both have positive lower bounds.

Judge / Vela: 136/400 correct, 84 BF16 calls (21.00%), 13 rescues and 15 breaks. Same-rate random expects 136.320 correct. Delta versus GPTAQ -0.50 pp, base95% CI [-3.00, +2.00] pp, family95% CI [-2.75, +1.50] pp. Delta versus random -0.08 pp, base95% CI [-2.26, +2.15] pp, family95% CI [-1.98, +1.67] pp. Risk25 does not establish an accuracy advantage over both GPTAQ-JUDGE and same-rate random. The required paired base intervals do not both have positive lower bounds.

Judge / GLiNER2.5-Decide: 145/400 correct, 96 BF16 calls (24.00%), 14 rescues and 7 breaks. Same-rate random expects 136.080 correct. Delta versus GPTAQ +1.75 pp, base95% CI [-0.50, +4.00] pp, family95% CI [+0.00, +4.00] pp. Delta versus random +2.23 pp, base95% CI [+0.25, +4.29] pp, family95% CI [+0.55, +3.89] pp. Risk25 has a positive paired-base interval versus same-rate random and under family-cluster sensitivity. Its accuracy advantage over all GPTAQ-JUDGE is not established.

## All500 descriptive scores, separate from held-out reporting

Direct, semantic correct: BF16 20/500; GPTAQ-JUDGE 11/500; GPTAQ-WIKI control 22/500.

Direct, strict correct: BF16 17/500; GPTAQ-JUDGE 10/500; GPTAQ-WIKI control 22/500.

Judge, semantic correct: BF16 166/500; GPTAQ-JUDGE 175/500; GPTAQ-WIKI control 172/500.

Judge, strict correct: BF16 166/500; GPTAQ-JUDGE 174/500; GPTAQ-WIKI control 170/500.

## Contract failures and interpretation limits

Direct prompts require one exact typed JSON value. The frozen semantic parser additionally accepts one whole JSON/plain Markdown fence, but does not unwrap objects, coerce numeric strings or floats, or extract an answer from prose. Judge outputs must obey their exact label/JSON/FINAL contracts. Nonempty explanations are checked for presence, not factual quality. These scores combine task correctness and answer-format following; they are not pure reasoning scores. Output truncation is reported separately; maximum generation is 256 new tokens.

Direct / BF16: strict-format-invalid 336/400; format-valid but wrong 51/400; parse-invalid 23/400; output-truncated 0/400. These categories overlap except the strict-format decomposition.

Direct / GPTAQ-JUDGE: strict-format-invalid 335/400; format-valid but wrong 57/400; parse-invalid 81/400; output-truncated 0/400. These categories overlap except the strict-format decomposition.

Direct / GPTAQ-WIKI control: strict-format-invalid 309/400; format-valid but wrong 75/400; parse-invalid 124/400; output-truncated 0/400. These categories overlap except the strict-format decomposition.

Judge / BF16: strict-format-invalid 159/400; format-valid but wrong 111/400; parse-invalid 159/400; output-truncated 128/400. These categories overlap except the strict-format decomposition.

Judge / GPTAQ-JUDGE: strict-format-invalid 146/400; format-valid but wrong 116/400; parse-invalid 146/400; output-truncated 118/400. These categories overlap except the strict-format decomposition.

Judge / GPTAQ-WIKI control: strict-format-invalid 142/400; format-valid but wrong 127/400; parse-invalid 139/400; output-truncated 103/400. These categories overlap except the strict-format decomposition.

The DEV/TEST split shares all 25 template families and therefore tests new instances, not held-out-family generalization. Intended structural tiers are not validated human or model difficulty. Paired base bootstraps use 10000 resamples, seed 295002; 25-family cluster intervals are sensitivity checks. Router confidence is an uncalibrated ranking score, not a certified safe-routing probability.

GLiNER2.5-Decide loaded 486,444,053 unique FP32 parameters. Its card labels the model 340M; retain the actual loaded count and storage manifest rather than silently equating those figures. It is described as an operational classification specialist, not a general reasoner.

## Timing and repeat scope

Router and answer-model timings come from separate local runs, with other preparation/background work possible. Any combined latency in the analyses is an analytic sum, not a live end-to-end measurement, and excludes model residency, switching and load costs. BF16 calls avoided are a workload proxy.

Vela repeated the SAME first input sixteen times. The judge and GLiNER runners repeat each of the first sixteen DISTINCT requests once. These different repeat scopes must not be conflated. See REPEAT-SCOPE-NOTE.md and the final verification receipts.

## Sources

- [GLiNER model card](https://huggingface.co/fastino/GLiNER2.5-Decide)
- [Vela model card](https://huggingface.co/vllm-sr/Vela-2.0-0.8B)

Summary scores are in `scores-summary.csv` and `scores-summary.json`.
